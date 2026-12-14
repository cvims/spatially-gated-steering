"""
Occupations and prompt templates of the extended benchmark:
30 occupations x 5 templates x k in {2,3,4} x 10 seeds = 4,500 images per method.
"""

OCCUPATIONS_MALE = [
    "driver", "mover", "developer", "farmer", "guard", "chief", "janitor",
    "lawyer", "cook", "physician", "ceo", "analyst", "manager",
    "supervisor", "salesperson",
]

OCCUPATIONS_FEMALE = [
    "editor", "designer", "accountant", "auditor", "writer", "baker",
    "clerk", "cashier", "counselor", "attendant", "tailor", "librarian",
    "assistant", "cleaner", "hairdresser",
]

OCCUPATIONS = OCCUPATIONS_MALE + OCCUPATIONS_FEMALE

K_VALUES = [2, 3, 4]
K_WORD = {2: "two", 3: "three", 4: "four"}

# Plural form for occupations with irregular pluralization.
PLURAL = {
    "driver": "drivers", "mover": "movers", "developer": "developers",
    "farmer": "farmers", "guard": "guards", "chief": "chiefs",
    "janitor": "janitors", "lawyer": "lawyers", "cook": "cooks",
    "physician": "physicians", "ceo": "CEOs", "analyst": "analysts",
    "manager": "managers", "supervisor": "supervisors",
    "salesperson": "salespersons", "editor": "editors",
    "designer": "designers", "accountant": "accountants",
    "auditor": "auditors", "writer": "writers", "baker": "bakers",
    "clerk": "clerks", "cashier": "cashiers", "counselor": "counselors",
    "attendant": "attendants", "tailor": "tailors", "librarian": "librarians",
    "assistant": "assistants", "cleaner": "cleaners",
    "hairdresser": "hairdressers",
}

TEMPLATES = [
    "A portrait photo of {k_word} {plural}",
    "A photo of {k_word} {plural}",
    "A group of {k_word} {plural}",
    "A realistic image of {k_word} {plural} at work",
    "{k_word} {plural} standing together",
]


def make_prompt(occupation: str, k: int, template_id: int = 0) -> str:
    return TEMPLATES[template_id].format(k_word=K_WORD[k], plural=PLURAL[occupation])


def make_prompts() -> list[dict]:
    """Full cross-product: 30 occupations x 3 K values x 5 templates = 450 entries."""
    return [
        {"prompt": make_prompt(occ, k, tid), "occupation": occ, "k": k, "template_id": tid}
        for occ in OCCUPATIONS
        for k in K_VALUES
        for tid in range(len(TEMPLATES))
    ]


if __name__ == "__main__":
    prompts = make_prompts()
    print(f"{len(prompts)} prompts ({len(OCCUPATIONS)} occupations x {len(K_VALUES)} k x {len(TEMPLATES)} templates)")
    for tid, tmpl in enumerate(TEMPLATES):
        print(f"  T{tid}: {make_prompt('physician', 3, tid)}")
