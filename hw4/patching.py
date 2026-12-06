from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace

import torch


def split_rel(template):
    parts = template.split('[X]')
    prefix = parts[0]
    after_x = parts[1] if len(parts) > 1 else ""
    infix_parts = after_x.split('[Y]')
    infix = infix_parts[0]
    sep = " "
    return prefix, infix, sep

def prompt_of(fact):
    prefix, infix, _ = split_rel(fact['template'])
    sub = fact['sub_label'] if 'sub_label' in fact else fact.get('sub', '')
    raw_prompt = f"{prefix}{sub}{infix}".strip()
    if raw_prompt:
        raw_prompt = raw_prompt[0].upper() + raw_prompt[1:]
    return raw_prompt

def _obj_text_of(template, obj):
    return f" {obj.strip()}"

class Patching:
    def __init__(self, model_name="google/gemma-3-1b-it", device=None, dtype=torch.float32,
                 model=None, tokenizer=None, min_gap_prob=0.1, min_gap_logit_diff=1.0, min_prob=0.5):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.min_gap = {"prob": min_gap_prob, "logit_diff": min_gap_logit_diff}
        self.min_prob = min_prob
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.tok = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(model_name)
        if model is None:
            model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        self.model = model.to(self.device).eval()
        self.model.requires_grad_(False)
        self.layers = self.model.model.layers
        self.n_layers = len(self.layers)
        self.d_model = self.model.config.hidden_size

    def tokenize(self, prompt):
        clean_prompt = prompt.rstrip()
        if clean_prompt and not clean_prompt[0].isupper():
            clean_prompt = clean_prompt[0].upper() + clean_prompt[1:]
        return self.tok(clean_prompt, return_tensors="pt").to(self.device)

    def show_tokens(self, prompt):
        ids = self.tokenize(prompt).input_ids[0]
        return list(enumerate(self.tok.convert_ids_to_tokens(ids)))

    def _obj_id(self, text):
        clean_text = f" {text.strip()}"
        return self.tok.encode(clean_text, add_special_tokens=False)[0]

    @staticmethod
    def _obj_text(ex, obj):
        return _obj_text_of(ex.fact["template"], obj)

    @torch.no_grad()
    def top_token(self, prompt):
        return int(self.model(**self.tokenize(prompt), use_cache=False).logits[0, -1].argmax())

    @torch.no_grad()
    def predict(self, x, topk=5):
        if isinstance(x, Example):
            prompt, otext = x.prompt, x.obj_text
        elif isinstance(x, dict):
            obj = x["obj_label"][0] if isinstance(x.get("obj_label"), list) else x.get("obj", "")
            prompt = prompt_of(x)
            otext = _obj_text_of(x["template"], obj)
        else:
            prompt, otext = x, None

        prompt = prompt.rstrip()
        if prompt:
            prompt = prompt[0].upper() + prompt[1:]
        if otext is not None:
            otext = f" {otext.strip()}"

        p = torch.softmax(self.model(**self.tokenize(prompt), use_cache=False).logits[0, -1].float(), -1)
        top = p.topk(topk)
        out = {"top": [(self.tok.decode(int(i)), round(v.item(), 4)) for v, i in zip(top.values, top.indices)]}
        if otext is not None:
            out["p_obj"] = p[self._obj_id(otext)].item()
        return out

    @torch.no_grad()
    def fact_probs(self, facts, score="first_token", batch_size=64):
        if score not in ("first_token", "sequence"):
            raise ValueError("score must be 'first_token' or 'sequence'")
        items = []
        for f in facts:
            prompt = prompt_of(f)
            obj = f["obj_label"][0] if isinstance(f.get("obj_label"), list) else f.get("obj", "")
            otext = f" {obj.strip()}"
            p_ids = self.tok(prompt).input_ids
            o_ids = self.tok.encode(otext, add_special_tokens=False)
            items.append((p_ids, o_ids if score == "sequence" else o_ids[:1]))

        order = sorted(range(len(items)), key=lambda i: len(items[i][0]) + len(items[i][1]))
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        out = [None] * len(items)

        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            seqs = [items[i][0] + items[i][1][:-1] for i in idx]
            width = max(len(x) for x in seqs)
            ids = torch.full((len(idx), width), pad, dtype=torch.long)
            attn = torch.zeros((len(idx), width), dtype=torch.long)
            for r, x in enumerate(seqs):
                ids[r, :len(x)] = torch.tensor(x)
                attn[r, :len(x)] = 1
            logits = self.model(input_ids=ids.to(self.device), attention_mask=attn.to(self.device), use_cache=False).logits.float()
            for r, i in enumerate(idx):
                p_ids, o_ids = items[i]
                start = len(p_ids) - 1
                logp = torch.log_softmax(logits[r, start:start + len(o_ids)], -1)
                tgt = torch.tensor(o_ids, device=self.device)
                tok_logp = logp[torch.arange(len(o_ids), device=self.device), tgt]
                out[i] = {"p_obj": tok_logp.sum().exp().item(), "top1": bool((logp.argmax(-1) == tgt).all()), "top1_token": self.tok.decode([logp.argmax(-1)])}
        return out

    def select_certain_facts(self, facts, threshold=None, score="first_token", require_top1=False, consistent=False, group_by="language", batch_size=64, verbose=True):
        threshold = self.min_prob if threshold is None else threshold
        res = self.fact_probs(facts, score, batch_size)
        ok = [r["p_obj"] >= threshold and (r["top1"] or not require_top1) for r in res]
        if consistent:
            key = lambda f: (f.get("language"), f.get("relation"), f.get("sub_uri", f["sub_label" ] if "sub_label" in f else f.get("sub", "")))
            bad = {key(f) for f, o in zip(facts, ok) if not o}
            ok = [key(f) not in bad for f in facts]
        kept = [{**f, **r} for f, r, o in zip(facts, res, ok) if o]
        if verbose:
            tot, keep = {}, {}
            for f, o in zip(facts, ok):
                g = f.get(group_by, "all")
                tot[g] = tot.get(g, 0) + 1
                keep[g] = keep.get(g, 0) + int(o)
            print(f"[select_certain_facts] Kept {len(kept)}/{len(facts)} (p_obj >= {threshold}): " + ", ".join(f"{g}: {keep[g]}/{tot[g]}" for g in tot))
        return kept

    def _module(self, l, kind):
        return {"resid": self.layers[l], "mlp": self.layers[l].mlp, "attn": self.layers[l].self_attn}[kind]

    @torch.no_grad()
    def run_with_cache(self, prompt):
        cache = {"resid": {}, "mlp": {}, "attn": {}}
        hooks = []
        for l in range(self.n_layers):
            for kind in cache:
                def hook(mod, inp, out, l=l, kind=kind):
                    cache[kind][l] = _hidden(out).detach().clone()
                hooks.append(self._module(l, kind).register_forward_hook(hook))
        try:
            logits = self.model(**self.tokenize(prompt), use_cache=False).logits[0, -1].float()
        finally:
            for h in hooks:
                h.remove()
        return logits, cache

    @torch.no_grad()
    def embedding_std(self, examples):
        vals = []
        for ex in examples:
            a, b = ex.sub_span
            cap = {}
            def pre(mod, args, kwargs):
                cap["h"] = _layer0_input(args, kwargs).detach().float()
            h = self.layers[0].register_forward_pre_hook(pre, with_kwargs=True)
            try:
                self.model(**self.tokenize(ex.prompt), use_cache=False)
            finally:
                h.remove()
            vals.append(cap["h"][0, a:b + 1].flatten())
        return torch.cat(vals).std().item()

    @staticmethod
    def _noise_pre_hook(noise, a, b):
        def pre(mod, args, kwargs):
            h = _layer0_input(args, kwargs).clone()
            h[:, a:b + 1] += noise.to(h.dtype)
            if args:
                args = (h,) + tuple(args[1:])
            else:
                kwargs = {**kwargs, "hidden_states": h}
            return args, kwargs
        return pre

    @torch.no_grad()
    def _run(self, prompt, noise=None, span=None, restore=None):
        ids = self.tokenize(prompt).input_ids
        hooks = []
        if noise is not None:
            ids = ids.repeat(noise.shape[0], 1)
            hooks.append(self.layers[0].register_forward_pre_hook(
                self._noise_pre_hook(noise, span[0], span[1]), with_kwargs=True))
        if restore is not None:
            kind, ls, dst, src, cache = restore
            for l in ls:
                def hook(mod, inp, out, l=l):
                    h = _hidden(out).clone()
                    h[:, dst] = cache[kind][l][:, src]
                    return _replace(out, h)
                hooks.append(self._module(l, kind).register_forward_hook(hook))
        try:
            logits = self.model(input_ids=ids, use_cache=False).logits[:, -1]
        finally:
            for h in hooks:
                h.remove()
        return logits.float()

    @staticmethod
    def _metric(logits, obj_id, obj_wrong_id, metric):
        if metric == "prob":
            return torch.softmax(logits, -1)[:, obj_id].mean().item()
        return (logits[:, obj_id] - logits[:, obj_wrong_id]).mean().item()

    def _fact_positions(self, prefix, sub, infix):
        n_pre = self.tokenize(prefix.rstrip()).input_ids.shape[1] if prefix else 1
        n_upto = self.tokenize(f"{prefix}{sub}").input_ids.shape[1]
        full = self.tokenize(f"{prefix}{sub}{infix}").input_ids[0]
        toks = [t.replace("▁", "") for t in self.tok.convert_ids_to_tokens(full)]
        upto = self.tokenize(f"{prefix}{sub}").input_ids[0]
        if full.shape[0] < n_upto or not torch.equal(full[:n_upto], upto):
            warnings.warn(f"{sub!r}: its tokens change when the infix is appended; sub positions may be off.")
        roles = [("<bos>", 0)] + [(toks[i], i) for i in range(1, n_pre)]
        roles += [("sub_first", n_pre), ("sub_last", n_upto - 1)]
        roles += [(toks[i], i) for i in range(n_upto, len(full))]
        roles[-1] = ("final", roles[-1][1])
        return roles

    def fact(self, f, positions="roles", group=None):
        prefix, infix, sep = split_rel(f["template"])
        sub = f["sub_label"] if "sub_label" in f else f.get("sub", "")
        obj = f["obj_label"][0] if isinstance(f["obj_label"], list) else f.get("obj", "")
        pos = self._fact_positions(prefix, sub, infix)
        d = dict(pos)
        first, last = d["sub_first"], d["sub_last"]
        meta = {"n_sub_tokens": last - first + 1, "group": group if group is not None else f.get("language")}
        prompt = f"{prefix}{sub}{infix}"
        common = dict(obj=obj, obj_text=sep + obj.strip(), sub_span=(first, last), name=sub, fact=f)
        if positions == "roles":
            return Example(prompt, positions=pos, meta=meta, **common)
        if positions != "sub":
            raise ValueError("positions must be 'roles' or 'sub'")
        ids = self.tokenize(prompt).input_ids[0]
        toks = [t.replace("▁", "") for t in self.tok.convert_ids_to_tokens(ids)]
        n_tok = len(toks)
        pos = [(toks[i], i) for i in range(first, last + 1)] + [("next", min(last + 1, n_tok - 1)), ("final", n_tok - 1)]
        meta["sub_cols"] = list(range(last - first + 1))
        return Example(prompt, positions=pos, meta=meta, **common)

    def activation_patching(self, examples, mode="noise", corrupt=None, kind="resid", window=1,
                            metric=None, obj_wrong=None, n_samples=10, noise_multiplier=3.0, seed=0):
        if mode not in ("counterfact", "noise"):
            raise ValueError("mode must be 'counterfact' or 'noise'")
        if kind not in ("resid", "mlp", "attn"):
            raise ValueError("kind must be 'resid', 'mlp' or 'attn'")
        single = isinstance(examples, Example)
        exs = [examples] if single else list(examples)
        metric = metric or ("logit_diff" if mode == "counterfact" else "prob")
        if mode == "counterfact":
            if corrupt is None:
                raise ValueError("mode='counterfact' needs `corrupt` (an Example or a list of Examples)")
            cors = list(corrupt) if isinstance(corrupt, (list, tuple)) else [corrupt] * len(exs)
            if len(cors) != len(exs):
                raise ValueError("`corrupt` must be one Example or match `examples` in length")
            noise_std = None
        else:
            cors = exs
            noise_std = noise_multiplier * self.embedding_std(exs)
        results = [self._patch_one(e, c, mode, kind, window, metric, obj_wrong, n_samples, noise_std, seed)
                   for e, c in zip(exs, cors)]
        return results[0] if single else results

    def _patch_one(self, ex, cor, mode, kind, window, metric, obj_wrong, n_samples, noise_std, seed):
        a = self._obj_id(ex.obj_text)
        if obj_wrong is not None:
            w = self._obj_id(self._obj_text(ex, obj_wrong))
        elif mode == "counterfact":
            w = self._obj_id(cor.obj_text)
        else:
            w = None
        if metric == "logit_diff":
            if w is None:
                raise ValueError("metric='logit_diff' needs a distractor: pass `obj_wrong=` in noise mode")
            if w == a:
                warnings.warn(f"{ex.name}: obj and distractor obj share their first token")
        if len(ex.positions) != len(cor.positions):
            raise ValueError(f"{ex.name} vs {cor.name}: different number of aligned positions")

        clean_logits, cache = self.run_with_cache(ex.prompt)
        m_clean = self._metric(clean_logits[None], a, w, metric)
        if mode == "counterfact":
            noise, span = None, None
        else:
            g = torch.Generator().manual_seed(seed)
            a0, b0 = ex.sub_span
            noise = (torch.randn(n_samples, b0 - a0 + 1, self.d_model, generator=g) * noise_std).to(self.device)
            span = ex.sub_span
        m_corr = self._metric(self._run(cor.prompt, noise=noise, span=span), a, w, metric)
        if abs(m_clean - m_corr) < self.min_gap[metric]:
            warnings.warn(f"{ex.name}: {metric} clean={m_clean:.3f} vs corrupted={m_corr:.3f}; normalized scores are unreliable")

        scores = torch.zeros(self.n_layers, len(ex.positions))
        for j, ((_, src), (_, dst)) in enumerate(zip(ex.positions, cor.positions)):
            for l in range(self.n_layers):
                lo = max(0, l - window // 2)
                ls = range(lo, min(self.n_layers, lo + window))
                lg = self._run(cor.prompt, noise=noise, span=span, restore=(kind, ls, dst, src, cache))
                scores[l, j] = (self._metric(lg, a, w, metric) - m_corr) / (m_clean - m_corr)
        return PatchingResult(scores, [r for r, _ in ex.positions], ex.name, mode, kind, metric, window, {"clean": m_clean, "corrupted": m_corr}, dict(ex.meta, prompt=ex.prompt, positions=ex.positions))

    @staticmethod
    def plot_single_fact(results, title=None, show=True):
        import matplotlib.pyplot as plt
        if isinstance(results, PatchingResult):
            results = [results]
        if isinstance(results, dict):
            panels = results
        else:
            panels = {f"{r.mode} | {r.kind} (w={r.window}) | {r.metric}": r for r in results}
        fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 5), squeeze=False)
        for ax, (name, r) in zip(axes[0], panels.items()):
            prompt_tokens = r.meta.get("positions", None)
            if prompt_tokens is not None:
                pos_mapping = dict(prompt_tokens)
                labels = []
                idx_to_tok = {v: k for k, v in pos_mapping.items()}
                for label in r.labels:
                    if label == "<bos>" and 0 in idx_to_tok:
                        labels.append(idx_to_tok[0])
                    elif label == "sub_first" and "sub_span" in r.meta:
                        sf_idx = r.meta["sub_span"][0]
                        labels.append(idx_to_tok.get(sf_idx, label))
                    elif label == "sub_last" and "sub_span" in r.meta:
                        sl_idx = r.meta["sub_span"][1]
                        labels.append(idx_to_tok.get(sl_idx, label))
                    elif label == "final" and len(idx_to_tok) > 0:
                        max_idx = max(idx_to_tok.keys())
                        labels.append(idx_to_tok[max_idx])
                    elif label in pos_mapping:
                        labels.append(label)
                    else:
                        labels.append(label)
            else:
                labels = r.labels

            im = ax.imshow(r.scores.numpy(), aspect="auto", origin="lower", cmap="RdBu_r", vmin=-1, vmax=1)
            ax.set_title(name, fontsize=9)
            ax.set_ylabel("layer")
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=90)
            fig.colorbar(im, ax=ax, fraction=0.046, label="normalized recovery")
        first = next(iter(panels.values()))
        fig.suptitle(title or first.name)
        fig.tight_layout()
        if show:
            plt.show()
        return fig

    @staticmethod
    def plot_multiple_facts(results, title=None, show=True):
        import matplotlib.pyplot as plt
        results = list(results)
        labels = results[0].labels
        if any(r.labels != labels for r in results):
            raise ValueError("all results need identical position labels")
        mean, std = Patching._nanstats(torch.stack([r.scores for r in results]))
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        for ax, (name, s, cmap, lo, hi) in zip(axes, [("mean", mean, "RdBu_r", -1, 1), ("std (disagreement)", std, "viridis", 0, 1)]):
            im = ax.imshow(s.numpy(), aspect="auto", origin="lower", cmap=cmap, vmin=lo, vmax=hi)
            ax.set_title(name)
            ax.set_ylabel("layer")
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=90)
            fig.colorbar(im, ax=ax, fraction=0.046)
        r0 = results[0]
        fig.suptitle(title or f"{len(results)} facts | {r0.mode} | {r0.kind} (w={r0.window}) | {r0.metric}")
        fig.tight_layout()
        if show:
            plt.show()
        return fig

    @staticmethod
    def _nanstats(stack):
        mask = ~torch.isnan(stack)
        n = mask.sum(0)
        x = torch.where(mask, stack, torch.zeros_like(stack))
        mean = x.sum(0) / n.clamp(min=1)
        var = torch.where(mask, (stack - mean) ** 2, torch.zeros_like(stack)).sum(0) / (n - 1).clamp(min=1)
        nan = torch.full_like(mean, float("nan"))
        mean = torch.where(n > 0, mean, nan)
        std = torch.where(n > 1, var.sqrt(), torch.where(n == 1, torch.zeros_like(mean), nan))
        return mean, std


    def plot_entity_groups(self, results, max_len=4, stat="mean", min_gap=0.1, vmax=1.0, title=None, show=True):
        """Patching maps grouped by the token length of the subject (entity): 1, 2, 3, ..., max_len+ tokens.

        results: a list of PatchingResult (from P.activation_patching(..., mode="noise") on a list of facts),
                or a dict {row_name: list of PatchingResult}, one figure row per entry, e.g.
                {"attn": res_attn, "mlp": res_mlp}. All results must share one layout:
            positions="sub"   (recommended: P.fact(f, positions="sub")). Every subject token is patched, and the
                              columns are aligned across entities as
                              sub_first | sub_mid | sub_last | next | final
                              sub_mid is the mean over the inner tokens (grey = n/a for entities with < 3 tokens).
                              For 1-token entities sub_first and sub_last are the same token, so they are equal.
                              Tokens are never averaged for 1-3 tokens; only the inner tokens of 4+ are.
            positions="roles" (the default of P.fact): the columns are the template tokens, which must be identical
                              for all results (same template); only sub_first and sub_last of the subject are patched.
        max_len: lengths >= max_len share the last column, labelled "max_len+" (4 -> panels 1, 2, 3, 4+).
        stat:    "mean" (normalized recovery averaged over the entities of the group) or "std" (their disagreement).
        min_gap: skip results with |baseline clean - baseline corrupted| < min_gap: their normalized scores divide by
                ~0 and can dominate the mean. The number skipped is printed. None keeps everything. This is the same
                quantity as Patching(min_gap_prob=...) when the metric is "prob".
        vmax:    colour limits are [-vmax, vmax] for "mean" and [0, vmax] for "std".
        Returns the matplotlib figure. Panel titles show n = number of entities in the group."""
        import warnings

        import matplotlib.pyplot as plt
        import numpy as np

        if stat not in ("mean", "std"):
            raise ValueError("stat must be 'mean' or 'std'")
        if max_len < 2:
            raise ValueError("max_len must be at least 2")
        rows = {"": results} if not isinstance(results, dict) else results
        rows = {name: list(rs) for name, rs in rows.items()}
        allres = [r for rs in rows.values() for r in rs]
        if not allres:
            raise ValueError("no results given")
        if any("n_sub_tokens" not in r.meta for r in allres):
            raise ValueError("results need meta['n_sub_tokens']: build the examples with P.fact(...)")

        # ---- one common column layout for all results
        layouts = {"sub_cols" in r.meta for r in allres}
        if len(layouts) > 1:
            raise ValueError("cannot mix results built with positions='sub' and positions='roles'")
        sub_layout = layouts.pop()
        if sub_layout:
            labels = ["sub_first", "sub_mid", "sub_last", "next", "final"]
        else:
            labels = list(allres[0].labels)
            bad = [r.name for r in allres if list(r.labels) != labels]
            if bad:
                raise ValueError(f"column labels differ between results (e.g. {bad[:3]}): different templates? "
                                "Use P.fact(f, positions='sub') to compare entities across templates/languages.")

        def columns(r):
            s = r.scores
            S = (s.detach().cpu().numpy() if hasattr(s, "detach") else np.asarray(s)).astype(float)
            if not sub_layout:
                return S
            m = len(r.meta["sub_cols"])
            if S.shape[1] != m + 2:
                raise ValueError(f"{r.name}: expected {m + 2} columns (sub tokens + next + final), got {S.shape[1]}")
            mid = S[:, 1:m - 1].mean(1) if m > 2 else np.full(S.shape[0], np.nan)
            return np.stack([S[:, 0], mid, S[:, m - 1], S[:, m], S[:, -1]], axis=1)

        names = [f"{k} token" + ("s" if k > 1 else "") for k in range(1, max_len)] + [f"{max_len}+ tokens"]
        bucket = lambda r: min(int(r.meta["n_sub_tokens"]), max_len) - 1

        cmap = plt.get_cmap("RdBu_r" if stat == "mean" else "viridis").copy()
        cmap.set_bad("#cfcfcf")                                   # grey = column does not exist for this length
        lo, hi = (-vmax, vmax) if stat == "mean" else (0.0, vmax)
        fig, axes = plt.subplots(len(rows), max_len, figsize=(3.2 * max_len + 1.4, 3.7 * len(rows) + 1.0),
                                squeeze=False, sharey=True, constrained_layout=True)
        im = None
        for i, (row_name, rs) in enumerate(rows.items()):
            kept = [r for r in rs if min_gap is None
                    or abs(r.baselines["clean"] - r.baselines["corrupted"]) >= min_gap]
            if len(kept) < len(rs):
                print(f"[plot_entity_groups] {row_name or 'row'}: skipped {len(rs) - len(kept)}/{len(rs)} results "
                      f"with |clean - corrupted| < {min_gap}")
            for j in range(max_len):
                ax = axes[i][j]
                group = [columns(r) for r in kept if bucket(r) == j]
                ax.set_title(f"{names[j]} (n={len(group)})", fontsize=9)
                if j == 0:
                    ax.set_ylabel(f"{row_name}\nlayer" if row_name else "layer")
                if not group:
                    ax.text(0.5, 0.5, "no entities", ha="center", va="center", transform=ax.transAxes, color="gray")
                    ax.set_xticks([])
                    continue
                stack = np.stack(group)                           # [n, layers, columns]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN columns / a single entity
                    s = np.nanmean(stack, axis=0) if stat == "mean" else np.nanstd(stack, axis=0, ddof=1)
                im = ax.imshow(s, aspect="auto", origin="lower", cmap=cmap, vmin=lo, vmax=hi)
                ax.set_xticks(range(len(labels)))
                ax.set_xticklabels(labels, rotation=90, fontsize=8)
        if im is not None:
            fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8,
                        label="normalized recovery" if stat == "mean" else "std of normalized recovery")
        r0 = allres[0]
        fig.suptitle(title or f"{stat} recovery by entity length | {r0.mode}, {r0.metric}, window={r0.window}")
        if show:
            plt.show()
        return fig


def _hidden(out):
    return out[0] if isinstance(out, tuple) else out


def _replace(out, h):
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


def _layer0_input(args, kwargs):
    return args[0] if args else kwargs["hidden_states"]


@dataclass
class Example:
    """A prompt plus everything patching needs to know about it (build with Patching.fact)."""
    prompt: str
    obj: str                         # plain obj, no leading space
    obj_text: str                    # rel's separator + obj: the continuation whose first token is scored
    positions: list                  # [(label, token_index)], aligned across examples
    sub_span: tuple                  # (first, last) token index of [X]
    name: str                        # = sub
    meta: dict = field(default_factory=dict)   # n_sub_tokens, group, sub_cols (sub layout)
    fact: dict = field(default_factory=dict)   # the source fact dict


@dataclass
class PatchingResult:
    scores: torch.Tensor             # [n_layers, n_positions]
    labels: list                     # one label per position (columns of `scores`)
    name: str
    mode: str
    kind: str
    metric: str
    window: int
    baselines: dict                  # {"clean": m_clean, "corrupted": m_corrupted}
    meta: dict = field(default_factory=dict)

    def select_roles(self, roles):
        """Keep only some columns, e.g. to compare templates with different infixes."""
        idx = [self.labels.index(r) for r in roles]
        meta = {k: v for k, v in self.meta.items() if k != "sub_cols"}      # column indices went stale
        return replace(self, scores=self.scores[:, idx], labels=list(roles), meta=meta)


@dataclass
class SubStudy:
    """Output of Patching.sub_patching."""
    results: dict      # kind -> list[PatchingResult]; raw, variable width: one column per sub token + next + final
    dropped: list      # [(group, sub, |p_clean - p_corrupted|)] skipped: the model does not know them

    def aligned(self, kind, how="rome", n=3):
        return Patching.align_sub_tokens(self.results[kind], how, n)
