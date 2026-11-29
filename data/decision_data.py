from dataclasses import dataclass


@dataclass(frozen=True)
class DecisionInput:
    state: str
    question: str
    options: tuple[str, ...] = ()
    kind: str = "choice"

    @property
    def num_options(self):
        return 2 if self.kind == "noul" else len(self.options)

    def spec(self):
        spec = {"type": self.kind, "instructions": self.question}
        if self.kind == "choice":
            if not 2 <= self.num_options <= 26:
                raise ValueError("A choice needs 2 to 26 options")
            # Use letter keys so duplicate option texts preserve their indices.
            spec["criteria"] = {chr(65 + i): text for i, text in enumerate(self.options)}
        elif self.kind != "noul":
            raise ValueError(f"Unsupported decision type: {self.kind}")
        return spec


@dataclass(frozen=True)
class DecisionExample:
    decision: DecisionInput
    target: int | None

    def __post_init__(self):
        if self.target is not None and not 0 <= self.target < self.decision.num_options:
            raise ValueError(f"Target {self.target} is outside the option list")


EMOTIONS = ("sadness", "joy", "love", "anger", "fear", "surprise")
UNFAIR_TOS = (
    "limitation of liability",
    "unilateral termination",
    "unilateral change",
    "content removal",
    "contract by using",
    "choice of law",
    "jurisdiction",
    "arbitration",
)


def commonsense_qa(row):
    choices = row["choices"]
    decision = DecisionInput("", row["question"], tuple(choices["text"]))
    key = row.get("answerKey")
    target = choices["label"].index(key) if key else None
    return DecisionExample(decision, target)


def emotion(row):
    decision = DecisionInput(row["text"], "What emotion is expressed in the text?", EMOTIONS)
    return DecisionExample(decision, row.get("label"))


def unfair_tos(row):
    labels = row.get("labels")
    for index, category in enumerate(UNFAIR_TOS):
        decision = DecisionInput(
            row["text"], f"Does this clause contain a term about {category}?", kind="noul"
        )
        # StartLux Noul reads Yes (true) before No (false).
        target = None if labels is None else int(index not in labels)
        yield DecisionExample(decision, target)
