const API = location.pathname.startsWith("/ui") ? "" : "http://localhost:8000";
const GROUPS = {
  "Patient Information": ["Patient_ID"],
  "Clinical Data": ["Age","Sex","Biopsy_Indication","SLE","Diabetes","Anticoagulant_Use","Systolic_BP_mmHg","Diastolic_BP_mmHg"],
  "Laboratory Data": ["Hemoglobin_g_dL","Platelets_per_uL","Creatinine_mg_dL","eGFR_mL_min_1_73m2","PT_seconds","INR","aPTT_seconds","Fibrinogen_mg_dL","Urine_Blood","Serum_Albumin_g_dL"],
  "Ultrasound Data": ["Renal_Vascularity","Cortical_Echogenicity","Cortical_Thickness_mm","Kidney_Size_cm"],
};
const LABELS = {Patient_ID:"Patient ID",Age:"Age (years)",Sex:"Sex",Biopsy_Indication:"Biopsy indication",SLE:"SLE",Diabetes:"Diabetes",Anticoagulant_Use:"Anticoagulant use",
  Systolic_BP_mmHg:"Systolic BP (mmHg)",Diastolic_BP_mmHg:"Diastolic BP (mmHg)",Hemoglobin_g_dL:"Hemoglobin (g/dL)",Platelets_per_uL:"Platelets (/µL)",Creatinine_mg_dL:"Creatinine (mg/dL)",
  eGFR_mL_min_1_73m2:"eGFR (mL/min/1.73m²)",PT_seconds:"PT (s)",INR:"INR",aPTT_seconds:"aPTT (s)",Fibrinogen_mg_dL:"Fibrinogen (mg/dL)",Urine_Blood:"Urine blood",Serum_Albumin_g_dL:"Serum albumin (g/dL)",
  Renal_Vascularity:"Renal vascularity",Cortical_Echogenicity:"Cortical echogenicity",Cortical_Thickness_mm:"Cortical thickness (mm)",Kidney_Size_cm:"Kidney size (cm)"};
const EXAMPLES = {
  P048:{Patient_ID:"P048",Age:59,Sex:"Female",Biopsy_Indication:"Systemic disease evaluation",SLE:"No",Diabetes:"Yes",Anticoagulant_Use:"Yes",Systolic_BP_mmHg:167,Diastolic_BP_mmHg:108,Hemoglobin_g_dL:10.1,Platelets_per_uL:156805,Creatinine_mg_dL:4.15,eGFR_mL_min_1_73m2:17,PT_seconds:14.2,INR:1.3,aPTT_seconds:39.3,Fibrinogen_mg_dL:140,Urine_Blood:"1+",Serum_Albumin_g_dL:3.1,Renal_Vascularity:"Abnormal",Cortical_Echogenicity:"Markedly increased",Cortical_Thickness_mm:4.7,Kidney_Size_cm:9.1},
  P005:{Patient_ID:"P005",Age:30,Sex:"Female",Biopsy_Indication:"Glomerular disease evaluation",SLE:"No",Diabetes:"No",Anticoagulant_Use:"No",Systolic_BP_mmHg:137,Diastolic_BP_mmHg:78,Hemoglobin_g_dL:12.4,Platelets_per_uL:230917,Creatinine_mg_dL:1.46,eGFR_mL_min_1_73m2:90,PT_seconds:12.5,INR:0.99,aPTT_seconds:25.8,Fibrinogen_mg_dL:240,Urine_Blood:"Negative",Serum_Albumin_g_dL:3.8,Renal_Vascularity:"Normal",Cortical_Echogenicity:"Normal",Cortical_Thickness_mm:8.4,Kidney_Size_cm:10.3},
};
const $ = id => document.getElementById(id); let schema = null;
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); kids.forEach(k => e.append(k)); return e; };

async function init() {
  try { schema = await (await fetch(`${API}/schema`)).json(); }
  catch { showErrors(["Cannot reach the backend. Start it with: uvicorn backend.main:app --port 8000"]); return; }
  const host = $("sections");
  for (const [title, fields] of Object.entries(GROUPS)) {
    const grid = el("div", {className: "grid"});
    fields.forEach(f => {
      const cats = schema.categories[f], r = schema.ranges[f]; let input;
      if (cats) { input = el("select", {name: f}, el("option", {value: "", textContent: "Select…"}), ...cats.map(c => el("option", {value: c, textContent: c}))); }
      else if (f === "Patient_ID") input = el("input", {name: f, type: "text", placeholder: "e.g. P001"});
      else input = el("input", {name: f, type: "number", step: "any", min: r[0], max: r[1], placeholder: `${r[0]} – ${r[1]}`});
      grid.append(el("label", {}, LABELS[f] || f, input));
    });
    host.append(el("section", {className: "card"}, el("h2", {textContent: title}), grid));
  }
}
function collect() { const d = {}; document.querySelectorAll("#sections [name]").forEach(i => { if (i.value !== "") d[i.name] = i.type === "number" ? Number(i.value) : i.value; }); return d; }
function fill(d) { document.querySelectorAll("#sections [name]").forEach(i => i.value = d[i.name] ?? ""); }
function showErrors(list) { const ul = $("errorList"); ul.replaceChildren(...list.map(t => el("li", {textContent: t}))); $("errors").hidden = false; $("result").hidden = true; $("errors").scrollIntoView({behavior: "smooth"}); }

document.querySelectorAll("[data-example]").forEach(b => b.onclick = async () => {
  const id = b.dataset.example; fill(EXAMPLES[id]);
  try { const blob = await (await fetch(`examples/${id}_ultrasound_demo.png`)).blob(); const f = new File([blob], `${id}_ultrasound_demo.png`, {type: "image/png"});
        const dt = new DataTransfer(); dt.items.add(f); $("image").files = dt.files; showPreview(f); } catch {}
  $("errors").hidden = true;
});
$("clear").onclick = () => { fill({}); $("image").value = ""; $("preview").hidden = true; $("errors").hidden = true; $("result").hidden = true; };
function showPreview(f) { const p = $("preview"); p.src = URL.createObjectURL(f); p.hidden = false; }
$("image").onchange = e => { const f = e.target.files[0]; f ? showPreview(f) : ($("preview").hidden = true); };

$("form").onsubmit = async e => {
  e.preventDefault(); $("errors").hidden = true; const btn = $("submit"); btn.disabled = true; btn.textContent = "Predicting…";
  try {
    const patient = collect(), file = $("image").files[0]; let res;
    if (file) { const fd = new FormData(); fd.append("patient_json", JSON.stringify(patient)); fd.append("image", file); res = await fetch(`${API}/predict-with-image`, {method: "POST", body: fd}); }
    else res = await fetch(`${API}/predict`, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(patient)});
    const data = await res.json();
    if (!res.ok) { const d = data.detail; showErrors(Array.isArray(d?.errors) ? d.errors : [typeof d === "string" ? d : JSON.stringify(d)]); return; }
    render(data);
  } catch (err) { showErrors(["Request failed: " + err.message]); }
  finally { btn.disabled = false; btn.textContent = "Predict bleeding risk"; }
};

function render(r) {
  $("result").hidden = false;
  const b = $("badge"); b.textContent = r.predicted_risk.toUpperCase(); b.className = "badge " + r.predicted_risk;
  $("modelNote").textContent = `Patient ${r.patient_id} · model: ${r.model}`;
  $("probs").replaceChildren(...["Low", "Moderate", "High"].map(c => { const p = r.probabilities[c];
    return el("div", {className: "bar"}, c, el("div", {className: "track"}, el("div", {className: `fill ${c}`, style: `width:${(p * 100).toFixed(1)}%`})), `${(p * 100).toFixed(1)}%`); }));
  const top = r.top_contributing_features, max = Math.max(...top.map(t => Math.abs(t.shap)), 1e-9);
  $("shap").replaceChildren(...top.map(t => el("div", {className: "shaprow"},
      el("div", {}, LABELS[t.feature] || t.feature, el("div", {className: "val", textContent: String(t.value)})),
      el("div", {}, el("div", {className: "sbar", style: `width:${Math.max(3, Math.abs(t.shap) / max * 100)}%;background:${t.shap > 0 ? "var(--up)" : "var(--down)"}`})),
      el("div", {textContent: (t.shap > 0 ? "+" : "") + t.shap.toFixed(3)}))));
  $("imgNote").textContent = r.image_model_probabilities ? "Image-only CNN probabilities: " + Object.entries(r.image_model_probabilities).map(([k, v]) => `${k} ${(v * 100).toFixed(0)}%`).join(", ") : "No image supplied: tabular-only model used.";
  $("result").scrollIntoView({behavior: "smooth"});
}
init();
