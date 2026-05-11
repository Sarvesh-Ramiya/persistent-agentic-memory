import logging
from app.services.ontology import canonicalize_rebel_relation, filter_valid_relations

logger = logging.getLogger(__name__)

_model = None
_tokenizer = None
_MODEL_NAME = "Babelscape/rebel-large"


def _load_model():
    global _model, _tokenizer
    if _model is None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        _tokenizer = AutoTokenizer.from_pretrained(_MODEL_NAME)
        _model = AutoModelForSeq2SeqLM.from_pretrained(_MODEL_NAME)


def _parse_rebel_output(text: str) -> list[dict]:
    triplets = []
    relation, subject, obj = '', '', ''
    text = text.strip()
    current = 'x'
    for token in text.replace("<s>", "").replace("<pad>", "").replace("</s>", "").split():
        if token == "<triplet>":
            current = 't'
            if relation != '':
                triplets.append({'head': subject.strip(), 'type': relation.strip(), 'tail': obj.strip()})
                relation = ''
            subject = ''
        elif token == "<subj>":
            current = 's'
            if relation != '':
                triplets.append({'head': subject.strip(), 'type': relation.strip(), 'tail': obj.strip()})
            obj = ''
        elif token == "<obj>":
            current = 'o'
            relation = ''
        else:
            if current == 't':
                subject += ' ' + token
            elif current == 's':
                obj += ' ' + token
            elif current == 'o':
                relation += ' ' + token
    if subject and relation and obj:
        triplets.append({'head': subject.strip(), 'type': relation.strip(), 'tail': obj.strip()})
    return triplets


def _chunk_text(text: str, max_words: int = 120) -> list[str]:
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks = []
    current_words: list[str] = []
    for sentence in sentences:
        words = sentence.split()
        if len(current_words) + len(words) > max_words and current_words:
            chunks.append(" ".join(current_words))
            current_words = words
        else:
            current_words.extend(words)
    if current_words:
        chunks.append(" ".join(current_words))
    return chunks


def extract_triplets_from_text(text: str) -> list[dict]:
    try:
        _load_model()
        chunks = _chunk_text(text)[:6]
        seen: set[tuple] = set()
        results: list[dict] = []

        for chunk in chunks:
            inputs = _tokenizer(chunk, return_tensors="pt", truncation=True, max_length=512)
            outputs = _model.generate(
                **inputs,
                max_length=256,
                length_penalty=0,
                num_beams=3,
                num_return_sequences=3,
            )
            for output in outputs:
                decoded = _tokenizer.decode(output, skip_special_tokens=False)
                for triplet in _parse_rebel_output(decoded):
                    key = (triplet["head"], triplet["type"], triplet["tail"])
                    if key not in seen:
                        seen.add(key)
                        results.append(triplet)

        return results
    except Exception:
        logger.warning("Rebel extraction failed, returning empty list", exc_info=True)
        return []


_RELATION_TAIL_TYPE: dict[str, tuple[str, bool]] = {
    "WORKS_AT":      ("Organization", True),
    "FOUNDED":       ("Organization", True),
    "ATTENDED":      ("Organization", True),
    "PART_OF":       ("Organization", True),
    "HAS_SKILL":     ("Skill",        True),
    "USES":          ("Skill",        True),
    "LOCATED_IN":    ("Location",     True),
    "LIVES_IN":      ("Location",     True),
    "INTERESTED_IN": ("Topic",        True),
    "WORKED_ON":     ("Project",      False),
    "AUTHORED":      ("Project",      False),
    "KNOWS":         ("Person",       False),
}


def rebel_triplets_to_entities_relations(
    triplets: list[dict], person_name: str
) -> tuple[list[dict], list[dict]]:
    name_to_index: dict[str, int] = {}
    entities: list[dict] = []

    def get_or_add_entity(name: str, entity_type: str, is_global: bool) -> int:
        if name in name_to_index:
            return name_to_index[name]
        idx = len(entities)
        entities.append({"name": name, "entity_type": entity_type, "is_global": is_global, "properties": {}})
        name_to_index[name] = idx
        return idx

    def infer_head_type(name: str) -> tuple[str, bool]:
        if name.lower() == person_name.lower():
            return "Person", False
        return "Person", False  # head in biographical text is almost always the subject person

    raw_relations: list[dict] = []

    for triplet in triplets:
        head = triplet.get("head", "").strip()
        tail = triplet.get("tail", "").strip()
        rel_raw = triplet.get("type", "").strip()

        if not head or not tail or not rel_raw:
            continue

        relation = canonicalize_rebel_relation(rel_raw)
        if relation is None:
            continue

        head_type, head_global = infer_head_type(head)
        tail_type, tail_global = _RELATION_TAIL_TYPE.get(relation, ("Topic", True))

        si = get_or_add_entity(head, head_type, head_global)
        oi = get_or_add_entity(tail, tail_type, tail_global)

        raw_relations.append({"subject_index": si, "relation": relation, "object_index": oi})

    valid_relations = filter_valid_relations(entities, raw_relations)
    return entities, valid_relations
