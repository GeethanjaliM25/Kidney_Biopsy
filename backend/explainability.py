"""Grouped SHAP explanations for the linear fusion / tabular models (exact for linear models)."""
import numpy as np, shap

def group_of(name, original_cols, image_prefix="img__", image_group="Ultrasound image (CNN)"):
    if name.startswith(image_prefix): return image_group
    base = name.split("__", 1)[1] if "__" in name else name
    hits = [c for c in original_cols if base == c or base.startswith(c + "_")]
    if not hits: raise KeyError(f"cannot map feature '{name}'")
    return max(hits, key=len)

class GroupedLinearExplainer:
    def __init__(self, model, background, feature_names, original_cols, image_group="Ultrasound image (CNN)"):
        self.model, self.image_group = model, image_group
        self.explainer = shap.LinearExplainer(model, background)
        self.groups = [group_of(n, original_cols, image_group=image_group) for n in feature_names]
        self.gnames = list(dict.fromkeys(self.groups))
        self.gidx = {g: [i for i, x in enumerate(self.groups) if x == g] for g in self.gnames}

    def explain(self, x_row, class_idx, display_values, top_k=7):
        sv = self.explainer.shap_values(x_row.reshape(1, -1))
        sv = np.stack(sv, -1) if isinstance(sv, list) else sv                 # (1, features, classes)
        contrib = {g: float(sv[0, idx, class_idx].sum()) for g, idx in self.gidx.items()}
        top = sorted(contrib, key=lambda g: abs(contrib[g]), reverse=True)[:top_k]
        return [dict(feature=g, value=display_values.get(g, ""), shap=round(contrib[g], 4),
                     direction="raises" if contrib[g] > 0 else "lowers") for g in top]
