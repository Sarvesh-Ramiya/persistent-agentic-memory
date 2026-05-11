import logging
import anthropic
import httpx
from app.core.config import settings
from app.ingestion.pipeline import ingest, ingest_structured
from app.services.memory_store import link_hub_to_profile, ensure_user_hub
from app.services.template_parser import parse_github, parse_reddit_structured
from app.services import rebel_extractor

logger = logging.getLogger(__name__)

_client: anthropic.AsyncAnthropic | None = None

def _get_client() -> anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        _client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
    return _client


async def _synthesize_profile(username: str, platform: str, raw: str) -> str:
    """Convert raw scraped activity into a narrative Claude can extract rich entities from."""
    response = await _get_client().messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=600,
        messages=[{
            "role": "user",
            "content": (
                f"Based on this {platform} activity data for user '{username}', "
                "write a concise factual profile about this person in plain sentences. "
                "Focus on: their skills and expertise, tools and technologies they use, "
                "professional background, interests, projects they work on, and communities they belong to. "
                "Be specific — name actual skills, technologies, companies, topics. "
                "Write it as direct statements: '{name} is a ... who works with ... and is interested in ...'\n\n"
                f"{raw}"
            ),
        }],
    )
    return response.content[0].text


_GH_HEADERS = {
    "Accept": "application/vnd.github+json",
    "User-Agent": "PAM-research/1.0",
}
_RD_HEADERS = {
    "User-Agent": "PAM-research/1.0 (personal knowledge graph)",
}


async def connect_github(username: str, user_id: str) -> dict:
    async with httpx.AsyncClient(headers=_GH_HEADERS, timeout=10.0) as client:
        profile_r = await client.get(f"https://api.github.com/users/{username}")
        if profile_r.status_code == 404:
            return {"error": f"GitHub user '{username}' not found."}
        if profile_r.status_code != 200:
            return {"error": f"GitHub API error {profile_r.status_code}."}

        profile = profile_r.json()

        repos_r = await client.get(
            f"https://api.github.com/users/{username}/repos",
            params={"sort": "updated", "per_page": 30, "type": "owner"},
        )
        repos = repos_r.json() if repos_r.status_code == 200 else []

    name = profile.get("name") or username

    entities, relations = parse_github(profile, repos)

    hub_name = await ensure_user_hub(user_id)
    result = await ingest_structured(entities, relations, user_id)
    await link_hub_to_profile(f"user_{user_id}", hub_name, name, "HAS_GITHUB_PROFILE")
    return {
        **result,
        "platform": "github",
        "display_name": name,
        "username": username,
        "avatar_url": profile.get("avatar_url", ""),
    }


async def connect_reddit(username: str, user_id: str) -> dict:
    async with httpx.AsyncClient(headers=_RD_HEADERS, timeout=15.0) as client:
        about_r = await client.get(
            f"https://www.reddit.com/user/{username}/about.json",
            follow_redirects=True,
        )
        if about_r.status_code == 404:
            return {"error": f"Reddit user '{username}' not found or profile is private."}
        if about_r.status_code != 200:
            return {"error": f"Reddit API error {about_r.status_code}."}

        about = about_r.json().get("data", {})

        posts_r = await client.get(
            f"https://www.reddit.com/user/{username}/submitted.json",
            params={"limit": 25, "sort": "top"},
            follow_redirects=True,
        )
        posts = (
            posts_r.json().get("data", {}).get("children", [])
            if posts_r.status_code == 200 else []
        )

        comments_r = await client.get(
            f"https://www.reddit.com/user/{username}/comments.json",
            params={"limit": 50, "sort": "top"},
            follow_redirects=True,
        )
        comments = (
            comments_r.json().get("data", {}).get("children", [])
            if comments_r.status_code == 200 else []
        )

    name  = about.get("name", username)
    karma = (about.get("link_karma") or 0) + (about.get("comment_karma") or 0)

    # Subreddit frequency
    subreddit_counts: dict[str, int] = {}
    for p in posts:
        sr = p["data"].get("subreddit")
        if sr:
            subreddit_counts[sr] = subreddit_counts.get(sr, 0) + 1
    for c in comments:
        sr = c["data"].get("subreddit")
        if sr:
            subreddit_counts[sr] = subreddit_counts.get(sr, 0) + 1
    top_subreddits = [sr for sr, _ in sorted(subreddit_counts.items(), key=lambda x: -x[1])[:10]]

    lines = [f"Reddit profile of u/{name} (total karma: {karma}):"]

    if top_subreddits:
        lines.append(f"Most active subreddits: {', '.join(top_subreddits)}")

    # Top posts — titles reveal interests, selftext reveals knowledge
    if posts:
        lines.append("\nTop posts by this user:")
        for p in posts[:10]:
            d = p["data"]
            title = d.get("title", "").strip()
            selftext = (d.get("selftext") or "").strip()[:300]
            sr = d.get("subreddit", "")
            if title:
                entry = f"  [{sr}] {title}"
                if selftext:
                    entry += f" — {selftext}"
                lines.append(entry)

    # Top comments — body text is the richest signal
    if comments:
        lines.append("\nTop comments by this user (what they know / think):")
        seen: set[str] = set()
        count = 0
        for c in comments:
            d = c["data"]
            body = (d.get("body") or "").strip()
            sr = d.get("subreddit", "")
            # skip deleted/removed, dedupe near-duplicates
            if not body or body in ("[deleted]", "[removed]") or body in seen:
                continue
            seen.add(body)
            lines.append(f"  [{sr}] {body[:400]}")
            count += 1
            if count >= 15:
                break

    hub_name = await ensure_user_hub(user_id)
    raw = "\n".join(lines)
    narrative = await _synthesize_profile(name, "Reddit", raw)

    structured_entities, structured_relations = parse_reddit_structured(about, subreddit_counts)

    triplets = rebel_extractor.extract_triplets_from_text(narrative)
    rebel_entities, rebel_relations = rebel_extractor.rebel_triplets_to_entities_relations(triplets, name)

    name_to_index: dict[str, int] = {}
    merged_entities: list[dict] = []

    def merge_entity(ent: dict) -> int:
        key = ent["name"]
        if key in name_to_index:
            return name_to_index[key]
        idx = len(merged_entities)
        merged_entities.append(ent)
        name_to_index[key] = idx
        return idx

    structured_index_map: list[int] = []
    for ent in structured_entities:
        structured_index_map.append(merge_entity(ent))

    rebel_index_map: list[int] = []
    for ent in rebel_entities:
        rebel_index_map.append(merge_entity(ent))

    merged_relations: list[dict] = []
    for rel in structured_relations:
        si, oi = rel.get("subject_index"), rel.get("object_index")
        if si is None or oi is None:
            continue
        merged_relations.append({
            "subject_index": structured_index_map[si],
            "relation": rel["relation"],
            "object_index": structured_index_map[oi],
        })

    for rel in rebel_relations:
        si, oi = rel.get("subject_index"), rel.get("object_index")
        if si is None or oi is None:
            continue
        merged_relations.append({
            "subject_index": rebel_index_map[si],
            "relation": rel["relation"],
            "object_index": rebel_index_map[oi],
        })

    result = await ingest_structured(merged_entities, merged_relations, user_id)
    await link_hub_to_profile(f"user_{user_id}", hub_name, name, "HAS_REDDIT_PROFILE")
    return {
        **result,
        "platform": "reddit",
        "display_name": name,
        "username": username,
        "top_subreddits": top_subreddits,
    }
