import json
from dataclasses import dataclass
from numbers import Integral


@dataclass(frozen=True)
class DecisionInput:
    state: str
    question: str
    options: tuple[str, ...] = ()
    kind: str = "choice"

    @property
    def num_options(self):
        return 2 if self.kind == "noul" else len(self.options)

    def spec(self, option_indices=None):
        spec = {"type": self.kind, "instructions": self.question}
        if self.kind == "choice":
            indices = tuple(range(self.num_options)) if option_indices is None else option_indices
            if not 2 <= len(indices) <= 26:
                raise ValueError("A single Choice readout needs 2 to 26 options")
            # Use letter keys so duplicate option texts preserve their indices.
            spec["criteria"] = {chr(65 + i): self.options[index] for i, index in enumerate(indices)}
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


def banking77(row, categories):
    """Use the official category order for numeric labels, or match original CSV category names."""
    categories = tuple(categories)
    if len(categories) != 77 or len(set(categories)) != 77:
        raise ValueError("BANKING77 needs 77 distinct categories in dataset order")
    label = row.get("label", row.get("category"))
    target = None
    if label is not None:
        target = int(label) if isinstance(label, Integral) else categories.index(label)
    options = tuple(category.replace("_", " ") for category in categories)
    decision = DecisionInput(row["text"], "Which banking intent best matches the customer request?", options)
    return DecisionExample(decision, target)


NLI_LABELS = ("Entailment", "Contradiction", "NotMentioned")
NLI_OPTIONS = ("The contract entails the statement", "The contract contradicts the statement", "Not mentioned")
WHEN2CALL_ACTIONS = ("direct", "tool_call", "request_for_info", "cannot_answer")
WHEN2CALL_OPTIONS = (
    "Answer the user directly",
    "Call an available tool",
    "Ask the user for missing information",
    "State that the request cannot be answered",
)


def contract_nli(split):
    """Convert an original ContractNLI JSON split to one decision per hypothesis–document pair."""
    for document in split["documents"]:
        annotations = document["annotation_sets"][0]["annotations"]
        for key, label in split["labels"].items():
            question = f'What is the relation between the contract and this statement? {label["hypothesis"]}'
            decision = DecisionInput(document["text"], question, NLI_OPTIONS)
            yield DecisionExample(decision, NLI_LABELS.index(annotations[key]["choice"]))


def when2call(row, *, action=None):
    """Use the same action choices for MCQ and SFT. Supply an action label for unlabeled SFT rows."""
    label = row.get("correct_answer") if action is None else action
    question = row.get("question")
    if question is None:
        question = "\n".join(message["content"] for message in row["messages"] if message["role"] == "user")
    tools = [json.loads(tool) if isinstance(tool, str) else tool for tool in row["tools"]]
    state = f"User request:\n{question}\n\nAvailable tools:\n{json.dumps(tools, ensure_ascii=False)}"
    decision = DecisionInput(state, "What should the assistant do?", WHEN2CALL_OPTIONS)
    return DecisionExample(decision, None if label is None else WHEN2CALL_ACTIONS.index(label))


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
