from preparation import fewrel as builder

ROLE_OVERRIDES = {
    ("country of citizenship", "TAIL"): ["country"],
    ("position held", "HEAD"): ["person"],
    ("position held", "TAIL"): ["position", "public office", "title of authority"],
    ("country", "TAIL"): ["country"],
    ("instance of", "HEAD"): ["instance", "entity"],
    ("subclass of", "HEAD"): ["subclass", "category"],
    ("subclass of", "TAIL"): ["superclass", "category"],
    ("is a list of", "HEAD"): ["list", "collection"],
    ("is a list of", "TAIL"): ["item", "topic"],
    ("continent", "TAIL"): ["continent"],
    ("official language", "TAIL"): ["language"],
    ("facet of", "HEAD"): ["facet", "aspect"],
    ("genre", "HEAD"): ["creative work", "artist"],
    ("movement", "HEAD"): ["person", "artwork", "artistic work", "building"],
    ("movement", "TAIL"): ["movement", "artistic movement"],
    ("diplomatic relation", "HEAD"): ["country", "state", "region"],
    ("child", "TAIL"): ["child", "person"],
    ("family name", "TAIL"): ["family name", "surname"],
    ("father", "TAIL"): ["father", "male parent"],
    ("industry", "TAIL"): ["industry"],
    ("industry", "HEAD"): ["organization", "entity", "profession"],
    ("named after", "TAIL"): ["named entity", "work", "place"],
    ("religion", "TAIL"): ["religion", "worldview"],
    ("position played on team / speciality", "TAIL"): ["position", "speciality"],
    ("given name", "TAIL"): ["given name", "first name"],
    ("main subject", "HEAD"): ["work", "publication", "performance"],
    ("main subject", "TAIL"): ["topic", "subject matter"],
    ("from narrative universe", "TAIL"): ["narrative universe", "fictional universe"],
    ("from narrative universe", "HEAD"): ["character", "place", "organization", "object"],
    ("languages spoken, written or signed", "TAIL"): ["language"],
    ("original language of film or TV show", "HEAD"): ["film", "television show"],
    ("original language of film or TV show", "TAIL"): ["language"],
    ("record label", "TAIL"): ["record label"],
    ("different from", "HEAD"): ["entity", "concept"],
    ("different from", "TAIL"): ["different entity", "different concept"],
    ("sports discipline competed in", "TAIL"): ["sport", "sports discipline"],
    ("opposite of", "HEAD"): ["concept", "entity"],
    ("opposite of", "TAIL"): ["opposite concept", "opposite entity"],
    ("said to be the same as", "HEAD"): ["entity", "concept"],
    ("said to be the same as", "TAIL"): ["same entity", "same concept"],
    ("constellation", "TAIL"): ["constellation"],
    ("constellation", "HEAD"): ["star", "astronomical object"],
    ("sport", "HEAD"): ["person", "team", "league", "position"],
    ("sport", "TAIL"): ["sport"],
    ("original broadcaster", "HEAD"): ["television show", "series"],
    ("original broadcaster", "TAIL"): ["television network", "broadcasting company"],
    ("field of this occupation", "HEAD"): ["occupation"],
    ("field of this occupation", "TAIL"): ["area of expertise", "specialty"],
}


TEMPLATE_OVERRIDES = {
    "position held": "[HEAD] currently or formerly holds [TAIL] .",
    "main subject": "[HEAD] has [TAIL] as its main subject .",
    "original language of film or TV show": "[HEAD] was originally created in [TAIL] .",
    "different from": "[HEAD] is different from [TAIL] .",
    "opposite of": "[HEAD] is the opposite of [TAIL] .",
    "said to be the same as": "[HEAD] is said to be the same as [TAIL] .",
    "original broadcaster": "[HEAD] was originally broadcast by [TAIL] .",
    "movement": "[HEAD] is or was associated with [TAIL] .",
    "industry": "[HEAD] is involved in [TAIL] .",
    "from narrative universe": "[HEAD] is or was from [TAIL] .",
    "constellation": "[HEAD] is in [TAIL] .",
    "sport": "[HEAD] is associated with or involved in [TAIL] .",
    "field of this occupation": "[HEAD] is associated with [TAIL] .",
}


def rebuild(target, bog_prompts, splits_dir):
    original_roles = builder.ROLE_OVERRIDES
    original_templates = builder.TEMPLATE_OVERRIDES
    try:
        builder.ROLE_OVERRIDES = ROLE_OVERRIDES
        builder.TEMPLATE_OVERRIDES = TEMPLATE_OVERRIDES
        builder.rebuild(target, bog_prompts, splits_dir)
    finally:
        builder.ROLE_OVERRIDES = original_roles
        builder.TEMPLATE_OVERRIDES = original_templates
