import torch
import transformers
from startlux_decide.loops import loop_cut
from startlux_decide.modelcfg import load_model_folder
from startlux_decide.pipeline import CLOSE, CONTEXT_MARGIN, CUT, DEFAULT_CONTEXT, MIN_ROOM
from startlux_decide.prompt import MAX_OPTIONS, check_tokenizer, from_systemone, messages, plain_prompt, think_prompt
from startlux_decide.readout import knockout_combine, knockout_finalists, knockout_groups

from generator.sample_res import DEFAULT_COUNT, Trajectories


DEFAULT_GATE = 0.9
DEFAULT_BUDGET = 4096
DEFAULT_LAYER_RATIO = 0.6


class StartLux:
    def __init__(self, model_path, *, device=None, dtype=None, hidden_layer=None, layer_ratio=DEFAULT_LAYER_RATIO):
        """Load AutoThink. Explicit hidden_layer indices follow transformers hidden_states."""
        folder = load_model_folder(model_path)
        if folder.kind != "auto_think":
            raise ValueError("Expected a StartLux AutoThink model")
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        dtype = dtype or (torch.bfloat16 if device.type == "cuda" else torch.float32)
        tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
        config = transformers.AutoConfig.from_pretrained(model_path)
        model_class = getattr(transformers, config.architectures[0])
        model = model_class.from_pretrained(model_path, dtype=dtype).to(device)
        self._setup(folder, tokenizer, model, hidden_layer, layer_ratio)

    def _setup(self, folder, tokenizer, model, hidden_layer, layer_ratio):
        self.folder, self.tokenizer = folder, tokenizer
        self.model = model.eval().requires_grad_(False)
        self.device = next(model.parameters()).device
        inner = model.model
        self.body = getattr(inner, "language_model", inner)
        depth = self.body.config.num_hidden_layers
        if hidden_layer is None:
            if not 0 < layer_ratio <= 1:
                raise ValueError("layer_ratio must be in (0, 1]")
            hidden_layer = max(1, round(layer_ratio * depth))
        self.hidden_layer = range(depth + 1)[hidden_layer]
        self.depth = depth
        self.hidden_size = self.body.config.hidden_size
        self.auto = folder.auto_think
        self.context_length = min(folder.native_context or DEFAULT_CONTEXT, DEFAULT_CONTEXT)
        letters = check_tokenizer(tokenizer)
        if folder.letter_token_ids and tuple(letters) != folder.letter_token_ids:
            raise ValueError("Decision config and tokenizer disagree on option token IDs")
        self.letter_ids = torch.tensor(letters, device=self.device)
        close_ids = self._encode("</think>")
        if len(close_ids) != 1:
            raise ValueError("Expected </think> to be a single token")
        self.stop_ids = set(close_ids)
        eos = model.generation_config.eos_token_id
        if eos is not None:
            self.stop_ids.update(eos if isinstance(eos, (list, tuple)) else [eos])

    def _encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _readout(self, token_ids, num_options, temperature, *, features=True):
        if len(token_ids) > self.context_length:
            raise ValueError("Decision readout exceeds the model context")
        ids = torch.tensor([token_ids], device=self.device)
        hidden = []
        hook = None
        if features and 0 < self.hidden_layer < self.depth:
            def capture(_module, _inputs, output):
                state = output[0] if isinstance(output, tuple) else output
                hidden.append(state[0, -1].clone())

            hook = self.body.layers[self.hidden_layer - 1].register_forward_hook(capture)
        try:
            output = self.body(
                input_ids=ids, use_cache=False, return_dict=True,
                output_hidden_states=features and self.hidden_layer == 0,
            )
        finally:
            if hook is not None:
                hook.remove()
        last = output.last_hidden_state[0, -1]
        weights = self.model.get_output_embeddings().weight
        weights = weights.index_select(0, self.letter_ids[:num_options])
        logits = weights.float() @ last.float()
        probabilities = (logits / temperature).softmax(dim=-1).cpu()
        if not features:
            return None, probabilities
        state = hidden[0] if hidden else last
        if self.hidden_layer == 0:
            state = output.hidden_states[0][0, -1]
        return state.to(device="cpu", copy=True), probabilities

    def _chat(self, decision, option_indices=None):
        return messages(from_systemone(decision.state, decision.spec(option_indices)))

    def _shortlist(self, decision, temperature):
        groups = knockout_groups(range(decision.num_options), self.folder.wide_group)
        group_probs = []
        for group in groups:
            ids = self._encode(plain_prompt(self.tokenizer, self._chat(decision, group)))
            _, probs = self._readout(ids, len(group), temperature, features=False)
            group_probs.append(probs.tolist())
        return knockout_finalists(groups, group_probs, self.folder.wide_keep, MAX_OPTIONS)

    def _expand_probs(self, probs, first, finalists):
        if first is None:
            return probs
        full = knockout_combine(dict(zip(finalists, probs.tolist())), first, self.folder.wide_residual)
        return probs.new_tensor([full[index] for index in range(len(first))])

    def _generate(self, token_ids, count, budget):
        ids = torch.tensor([token_ids], device=self.device)
        sampling = self.auto.sampling
        generated = self.model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            do_sample=True,
            num_return_sequences=count,
            max_new_tokens=budget,
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            top_k=sampling.top_k,
            eos_token_id=sorted(self.stop_ids),
            pad_token_id=self.tokenizer.pad_token_id,
            return_dict_in_generate=False,
        )
        for continuation in generated[:, ids.shape[1]:].tolist():
            stop = next((i for i, token in enumerate(continuation) if token in self.stop_ids), None)
            text = self.tokenizer.decode(continuation[:stop], skip_special_tokens=True)
            cut = loop_cut(text) if stop is None and self.auto.chunk_tokens else None
            if cut is not None:
                text = text[:cut]
            suffix = CUT if stop is None and cut is None else CLOSE
            yield text, suffix

    @torch.no_grad()
    def sample(self, decision, count=DEFAULT_COUNT, *, gate=DEFAULT_GATE, budget=DEFAULT_BUDGET, think_mode=None):
        """Read the initial decision and batch-sample thoughts when the gate allows it."""
        gate = DEFAULT_GATE if gate is None else gate
        budget = DEFAULT_BUDGET if budget is None else budget
        think_mode = self.auto.think_mode if think_mode is None else think_mode
        if count < 1 or budget < 1 or not 0 <= gate <= 1:
            raise ValueError("Expected positive count and budget and a gate in [0, 1]")
        if think_mode not in {"auto", "always", "never"}:
            raise ValueError(f"Unknown think_mode: {think_mode}")

        size, kind = decision.num_options, decision.kind
        temperature = self.folder.temperature(kind)
        first = finalists = None
        if kind == "choice" and size > MAX_OPTIONS:
            first, finalists = self._shortlist(decision, temperature)
            size = len(finalists)
        chat = self._chat(decision, finalists)
        initial = self._encode(plain_prompt(self.tokenizer, chat))
        initial_hidden, first_pass = self._readout(initial, size, temperature)
        # Like official AutoThink, gate on the final-round readout before distributing the residual.
        should_think = think_mode == "always" or (think_mode == "auto" and first_pass.max().item() < gate)
        initial_probs = self._expand_probs(first_pass, first, finalists)
        hidden, probabilities, thoughts = [initial_hidden], [], []
        if should_think:
            prompt = think_prompt(self.tokenizer, chat)
            start = self._encode(prompt + self.auto.prefix)
            room = self.context_length - max(len(initial), len(start)) - CONTEXT_MARGIN
            if room > MIN_ROOM:
                temperature = self.auto.think_temperature.get(kind, temperature)
                for text, suffix in self._generate(start, count, min(budget, room)):
                    thought = (self.auto.prefix + text).replace("<think>", "", 1).replace("</think>", "").strip()
                    tail = self.auto.tail_chars
                    seen = "[...]\n" + thought[-tail:] if tail and len(thought) > tail else thought
                    ids = self._encode(prompt + seen + suffix)
                    state, probs = self._readout(ids, size, temperature)
                    hidden.append(state)
                    probabilities.append(self._expand_probs(probs, first, finalists))
                    thoughts.append(thought)
        return Trajectories(
            torch.stack(hidden),
            initial_probs,
            torch.stack(probabilities) if probabilities else initial_probs.new_empty((0, decision.num_options)),
            tuple(thoughts),
        )
