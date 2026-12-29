import json

ROLE_OVERRIDES = {
    ("part of", "HEAD"): ["entity"],
    ("part of", "TAIL"): ["larger entity"],
    ("position held", "HEAD"): ["person", "organization"],
    ("position held", "TAIL"): ["position", "public office", "title of authority"],
    ("performer", "HEAD"): ["song", "musical work"],
    ("original language of film or TV show", "HEAD"): ["film", "television show"],
    ("original language of film or TV show", "TAIL"): ["language"],
    ("architect", "TAIL"): ["architect", "person", "architectural firm"],
    ("country of citizenship", "TAIL"): ["country"],
    ("member of political party", "TAIL"): ["political party"],
    ("residence", "TAIL"): ["place", "residence"],
    ("instrument", "TAIL"): ["musical instrument"],
    ("genre", "TAIL"): ["genre"],
    ("followed by", "HEAD"): ["later event", "later entity", "later unit"],
    ("followed by", "TAIL"): ["earlier event", "earlier entity", "earlier unit"],
    ("follows", "HEAD"): ["later event", "later sequence", "later entity"],
    ("follows", "TAIL"): ["earlier event", "earlier sequence", "earlier entity"],
    ("spouse", "TAIL"): ["person", "spouse"],
    ("director", "TAIL"): ["director", "person"],
    ("screenwriter", "TAIL"): ["screenwriter", "author"],
    ("religion", "TAIL"): ["religion", "worldview"],
    ("licensed to broadcast to", "HEAD"): ["radio station", "television station"],
    ("mother", "HEAD"): ["child", "person"],
    ("competition class", "HEAD"): ["competitor", "athlete"],
    ("competition class", "TAIL"): ["weight class", "competition class"],
    ("subsidiary", "HEAD"): ["organization", "parent company", "parent organization"],
    ("subsidiary", "TAIL"): ["subsidiary company", "subsidiary organization", "organization unit"],
    ("has part", "HEAD"): ["entity", "group", "event", "whole"],
    ("has part", "TAIL"): ["part", "component", "section", "member"],
    ("original broadcaster", "HEAD"): ["radio program", "television program", "work", "event"],
    ("original broadcaster", "TAIL"): [
        "broadcaster",
        "radio station",
        "television station",
        "television channel",
        "network",
    ],
}


VERB_REWRITES = {
    ("was", "/", "is"): ["is", "or", "was"],
    ("is", "/", "was"): ["is", "or", "was"],
    ("was", "/", "were"): ["is", "or", "was"],
    ("played", "/", "plays"): ["plays", "or", "played"],
    ("held", "/", "holds"): ["holds", "or", "held"],
    ("has", "/", "had"): ["has", "or", "had"],
    ("had", "/", "has"): ["has", "or", "had"],
}


TEMPLATE_OVERRIDES = {
    "position held": "[HEAD] currently or formerly holds [TAIL] .",
    "subsidiary": "[HEAD] has [TAIL] as a subsidiary .",
    "has part": "[HEAD] has [TAIL] as a part .",
    "original broadcaster": "[HEAD] was originally broadcast by [TAIL] .",
    "competition class": "[HEAD] is classified in [TAIL] .",
}


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def dataset_relations(splits_dir):
    relations = set()
    for split_file in splits_dir.glob("*_*/**/*.json"):
        if split_file.name not in {"train.json", "dev.json", "test.json"}:
            continue
        for item in load_json(split_file):
            for subject in item.get("subject", []):
                relations.add(str(subject[-1]).strip())
    return relations


def marker_parenthetical(tokens, marker):
    marker_token = f"[{marker}]"
    marker_index = tokens.index(marker_token)
    if marker_index + 1 >= len(tokens) or tokens[marker_index + 1] != "(":
        return marker_index, marker_index + 1, None

    end = marker_index + 2
    while end < len(tokens) and tokens[end] != ")":
        end += 1
    if end == len(tokens):
        raise ValueError(f"Unclosed role parenthetical after {marker_token}")
    return marker_index, end + 1, tokens[marker_index + 2 : end]


def split_roles(content):
    parts = []
    current = []
    index = 0
    while index < len(content):
        token = content[index].lower()
        if token == "such" and index + 1 < len(content) and content[index + 1].lower() == "as":
            if current:
                parts.append(current)
                current = []
            index += 2
            continue
        if token in {",", "or", "and", "typically", "usually"}:
            if current:
                parts.append(current)
                current = []
            index += 1
            continue
        if token in {"a", "an", "the"} and not current:
            index += 1
            continue
        if token in {"etc", "."}:
            index += 1
            continue
        current.append(token)
        index += 1
    if current:
        parts.append(current)

    roles = []
    for part in parts:
        while part and part[0] in {"a", "an", "the", "similar"}:
            part = part[1:]
        part = [token for token in part if token not in {"a", "an", "the"}]
        phrase = " ".join(part).replace(" - ", "-").strip(" ,.")
        if phrase and phrase not in roles:
            roles.append(phrase)
    return roles


def relation_roles(relation, template_tokens, marker):
    override = ROLE_OVERRIDES.get((relation, marker))
    marker_index, block_end, content = marker_parenthetical(template_tokens, marker)
    if override is not None:
        return marker_index, block_end, override
    if content is None:
        raise ValueError(f"No role description or override for {relation}/{marker}")
    roles = split_roles(content)
    if not roles:
        raise ValueError(f"Empty role description for {relation}/{marker}")
    return marker_index, block_end, roles


def append_role_surface(output, roles, positions):
    for role_index, role in enumerate(roles):
        if role_index:
            if role_index == len(roles) - 1:
                output.append("or")
            else:
                output.append(",")
        role_tokens = role.split()
        positions.extend(range(len(output), len(output) + len(role_tokens)))
        output.extend(role_tokens)


def append_template_token(output, template_tokens, index):
    triple = tuple(template_tokens[index : index + 3])
    replacement = VERB_REWRITES.get(triple)
    if replacement is not None:
        output.extend(replacement)
        return index + 3
    output.append(template_tokens[index])
    return index + 1


def build_row(bog_row):
    relation = str(bog_row["relation"]).strip()
    template = TEMPLATE_OVERRIDES.get(relation, str(bog_row["template"]))
    template_tokens = template.split()
    if template_tokens.count("[HEAD]") != 1 or template_tokens.count("[TAIL]") != 1:
        raise ValueError(f"Expected exactly one HEAD and TAIL marker for {relation}")

    head_start, head_end, head_roles = relation_roles(relation, template_tokens, "HEAD")
    tail_start, tail_end, tail_roles = relation_roles(relation, template_tokens, "TAIL")
    blocks = {
        head_start: (head_end, head_roles, "head"),
        tail_start: (tail_end, tail_roles, "tail"),
    }

    description = relation.split() + ["is", "a", "relation", "where"]
    head_positions = []
    tail_positions = []
    index = 0
    while index < len(template_tokens):
        block = blocks.get(index)
        if block is not None:
            block_end, roles, role_type = block
            positions = head_positions if role_type == "head" else tail_positions
            append_role_surface(description, roles, positions)
            index = block_end
            continue
        index = append_template_token(description, template_tokens, index)

    return {
        "relation": relation,
        "description": description,
        "h": head_roles,
        "t": tail_roles,
        "head_pos": head_positions,
        "tail_pos": tail_positions,
    }


def validate(rows, used_relations):
    if len(rows) != len(used_relations) or len({row["relation"] for row in rows}) != len(used_relations):
        raise ValueError(f"Expected exactly {len(used_relations)} unique dataset relations")
    if {row["relation"] for row in rows} != used_relations:
        raise ValueError("Generated relations do not exactly match FewRel splits")

    forbidden_position_tokens = {"a", "an", "the", "or", ",", ".", "[HEAD]", "[TAIL]"}

    def has_marked_phrase(description, phrase, marked_positions):
        phrase_tokens = phrase.split()
        marked = set(marked_positions)
        for start in range(len(description) - len(phrase_tokens) + 1):
            end = start + len(phrase_tokens)
            if description[start:end] == phrase_tokens and all(
                position in marked for position in range(start, end)
            ):
                return True
        return False

    for row in rows:
        relation_tokens = row["relation"].split()
        description = row["description"]
        if description[: len(relation_tokens)] != relation_tokens:
            raise ValueError(f"Description prefix does not match label: {row['relation']}")
        if description[len(relation_tokens)] != "is":
            raise ValueError(f"Description does not follow 'relation_label is': {row['relation']}")
        if "[HEAD]" in description or "[TAIL]" in description:
            raise ValueError(f"Unresolved BoG marker: {row['relation']}")
        if not row["h"] or not row["t"] or not row["head_pos"] or not row["tail_pos"]:
            raise ValueError(f"Missing role annotation: {row['relation']}")
        if set(row["head_pos"]) & set(row["tail_pos"]):
            raise ValueError(f"Overlapping head/tail positions: {row['relation']}")
        for position in row["head_pos"] + row["tail_pos"]:
            if not 0 <= position < len(description):
                raise ValueError(f"Out-of-range role position: {row['relation']}")
            if description[position] in forbidden_position_tokens:
                raise ValueError(
                    f"Invalid role token {description[position]!r} at {position}: {row['relation']}"
                )
        for role in row["h"]:
            if not has_marked_phrase(description, role, row["head_pos"]):
                raise ValueError(f"Unaligned head role {role!r}: {row['relation']}")
        for role in row["t"]:
            if not has_marked_phrase(description, role, row["tail_pos"]):
                raise ValueError(f"Unaligned tail role {role!r}: {row['relation']}")


def rebuild(target, bog_prompts, splits_dir):
    bog_rows = load_json(bog_prompts)
    used_relations = dataset_relations(splits_dir)
    rows = [build_row(row) for row in bog_rows]
    validate(rows, used_relations)

    temporary = target.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(rows, file, ensure_ascii=False, indent=4)
        file.write("\n")
    temporary.replace(target)
    print(f"Rebuilt and validated {len(rows)} relation descriptions.")
