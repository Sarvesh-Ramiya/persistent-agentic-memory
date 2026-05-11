from collections import Counter


def parse_github(profile: dict, repos: list) -> tuple[list[dict], list[dict]]:
    entities: list[dict] = []
    relations: list[dict] = []

    username = profile.get("login", "")
    name = profile.get("name") or username
    bio = profile.get("bio") or ""
    company = (profile.get("company") or "").strip().lstrip("@")
    location = profile.get("location") or ""

    person = {
        "name": name,
        "entity_type": "Person",
        "is_global": False,
        "properties": {
            "github_username": username,
            "github_url": f"https://github.com/{username}",
            "bio": bio,
        },
    }
    entities.append(person)
    person_idx = 0

    if company:
        entities.append({"name": company, "entity_type": "Organization", "is_global": True, "properties": {}})
        relations.append({"subject_index": person_idx, "relation": "WORKS_AT", "object_index": len(entities) - 1})

    if location:
        entities.append({"name": location, "entity_type": "Location", "is_global": True, "properties": {}})
        relations.append({"subject_index": person_idx, "relation": "LOCATED_IN", "object_index": len(entities) - 1})

    lang_counts: dict[str, int] = {}
    topic_counts: dict[str, int] = {}
    project_repos: list[dict] = []

    for repo in repos:
        if repo.get("fork"):
            continue
        lang = repo.get("language")
        if lang:
            lang_counts[lang] = lang_counts.get(lang, 0) + 1
        for topic in repo.get("topics") or []:
            topic_counts[topic] = topic_counts.get(topic, 0) + 1
        desc = repo.get("description") or ""
        if desc:
            project_repos.append(repo)

    top_langs = [l for l, _ in sorted(lang_counts.items(), key=lambda x: -x[1])[:8]]
    for lang in top_langs:
        entities.append({"name": lang, "entity_type": "Skill", "is_global": True, "properties": {}})
        relations.append({"subject_index": person_idx, "relation": "HAS_SKILL", "object_index": len(entities) - 1})

    seen_topics: set[str] = set()
    topic_count = 0
    for topic, _ in sorted(topic_counts.items(), key=lambda x: -x[1]):
        if topic_count >= 10:
            break
        if topic in seen_topics:
            continue
        seen_topics.add(topic)
        entities.append({"name": topic, "entity_type": "Topic", "is_global": True, "properties": {}})
        relations.append({"subject_index": person_idx, "relation": "INTERESTED_IN", "object_index": len(entities) - 1})
        topic_count += 1

    for repo in project_repos[:8]:
        proj = {
            "name": repo["name"],
            "entity_type": "Project",
            "is_global": False,
            "properties": {
                "description": repo.get("description") or "",
                "url": repo.get("html_url") or "",
                "stars": str(repo.get("stargazers_count") or 0),
            },
        }
        entities.append(proj)
        relations.append({"subject_index": person_idx, "relation": "WORKED_ON", "object_index": len(entities) - 1})

    return entities, relations


def parse_reddit_structured(about: dict, subreddit_counts: dict[str, int]) -> tuple[list[dict], list[dict]]:
    entities: list[dict] = []
    relations: list[dict] = []

    name = about.get("name", "")
    karma = (about.get("link_karma") or 0) + (about.get("comment_karma") or 0)

    person = {
        "name": name,
        "entity_type": "Person",
        "is_global": False,
        "properties": {
            "reddit_username": name,
            "reddit_karma": str(karma),
        },
    }
    entities.append(person)
    person_idx = 0

    top_subreddits = [sr for sr, _ in sorted(subreddit_counts.items(), key=lambda x: -x[1])[:8]]
    for sr in top_subreddits:
        entities.append({
            "name": sr,
            "entity_type": "Topic",
            "is_global": True,
            "properties": {"source": "reddit_subreddit"},
        })
        relations.append({"subject_index": person_idx, "relation": "INTERESTED_IN", "object_index": len(entities) - 1})

    return entities, relations
