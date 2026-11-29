import torch
import transformers
from startlux_decide.loops import loop_cut
from startlux_decide.modelcfg import load_model_folder
from startlux_decide.pipeline import CLOSE, CONTEXT_MARGIN, CUT, DEFAULT_CONTEXT, MIN_ROOM
from startlux_decide.prompt import check_tokenizer, from_systemone, messages, plain_prompt, think_prompt

from generator.sample_res import Trajectories


class StartLux:
    def __init__(self, model_path, *, device=None, dtype=None, hidden_layer=-1):
        """Load a local AutoThink snapshot. Layer indices follow transformers hidden_states."""
        folder = load_model_folder(model_path)
        if folder.kind != "auto_think":
            raise ValueError("Expected a StartLux AutoThink model")
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        dtype = dtype or (torch.bfloat16 if device.type == "cuda" else torch.float32)
        tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
        config = transformers.AutoConfig.from_pretrained(model_path)
        model_class = getattr(transformers, config.architectures[0])
        model = model_class.from_pretrained(model_path, dtype=dtype).to(device)
        self._setup(folder, tokenizer, model, hidden_layer)

    def _setup(self, folder, tokenizer, model, hidden_layer):
        self.folder, self.tokenizer = folder, tokenizer
        self.model = model.eval().requires_grad_(False)
        self.device = next(model.parameters()).device
        inner = model.model
        self.body = getattr(inner, "language_model", inner)
        self.hidden_layer = hidden_layer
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

    def _readout(self, token_ids, num_options, temperature):
        ids = torch.tensor([token_ids], device=self.device)
        output = self.body(
            input_ids=ids, use_cache=False, return_dict=True,
            output_hidden_states=self.hidden_layer != -1,
        )
        last = output.last_hidden_state[0, -1]
        hidden = last if self.hidden_layer == -1 else output.hidden_states[self.hidden_layer][0, -1]
        weights = self.model.get_output_embeddings().weight
        weights = weights.index_select(0, self.letter_ids[:num_options])
        logits = weights.float() @ last.float()
        return hidden.to(device="cpu", copy=True), (logits / temperature).softmax(dim=-1).cpu()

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
    def sample(self, decision, count, *, gate=None, budget=None, think_mode=None):
        """Read the initial decision and batch-sample thoughts when the gate allows it."""
        gate = self.auto.gate if gate is None else gate
        budget = self.auto.budget if budget is None else budget
        think_mode = self.auto.think_mode if think_mode is None else think_mode
        if count < 1 or budget < 1 or not 0 <= gate <= 1:
            raise ValueError("Expected positive count and budget and a gate in [0, 1]")
        if think_mode not in {"auto", "always", "never"}:
            raise ValueError(f"Unknown think_mode: {think_mode}")

        chat = messages(from_systemone(decision.state, decision.spec()))
        initial = self._encode(plain_prompt(self.tokenizer, chat))
        if len(initial) > self.context_length:
            raise ValueError("Initial readout exceeds the model context")
        size, kind = decision.num_options, decision.kind
        temperature = self.folder.temperature(kind)
        initial_hidden, initial_probs = self._readout(initial, size, temperature)
        should_think = think_mode == "always" or (think_mode == "auto" and initial_probs.max().item() < gate)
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
                    probabilities.append(probs)
                    thoughts.append(thought)
        return Trajectories(
            torch.stack(hidden),
            initial_probs,
            torch.stack(probabilities) if probabilities else initial_probs.new_empty((0, size)),
            tuple(thoughts),
        )
