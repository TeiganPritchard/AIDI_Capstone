"use strict";
const $ = id => document.getElementById(id);
const label = name => name.replaceAll("_", " ").replace(/^./, char => char.toUpperCase());
const pct = value => `${(value * 100).toFixed(1)}%`;
const units = { recovery_score: "/100", sleep_quality: "/10", fatigue_index: "index", training_load: "load", stress_level: "/1", hydration_level: "%" };
let schema, latestFeatures, revision = 0, explainingRevision = null;

function paintSlider(slider) {
  const position = (slider.valueAsNumber - Number(slider.min)) / (Number(slider.max) - Number(slider.min));
  slider.style.setProperty("--position", `${Math.max(0, Math.min(1, position)) * 100}%`);
  slider.setAttribute("aria-valuetext", `${slider.value} ${units[slider.dataset.feature]}`);
}

function setFeatureValue(name, value) {
  $("session-form").elements.namedItem(name).value = value;
  const slider = $(`${name}-slider`);
  if (slider) {
    slider.value = value;
    paintSlider(slider);
  }
}

async function request(path, body) {
  const response = await fetch(path, body === undefined ? undefined : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "The request could not be completed.");
  return result;
}

function invalidate() {
  revision++;
  latestFeatures = null;
  $("result").hidden = true;
  $("empty-result").hidden = false;
  $("result-badge").textContent = "Inputs changed";
  $("form-status").textContent = "Check your session again to update your outlook.";
  $("form-status").className = "form-status";
}

function render(result) {
  const high = result.prediction === "High Risk";
  document.querySelector(".result-card").classList.toggle("high-risk", high);
  $("empty-result").hidden = true;
  $("result").hidden = false;
  $("result-badge").textContent = "CHECK-IN COMPLETE";
  $("classification").textContent = result.prediction;
  $("probability").textContent = pct(result.probability);
  $("risk-fill").style.width = pct(result.probability);
  $("cutoff-marker").style.left = pct(result.cutoff);
  $("risk-track").setAttribute("aria-label", `High Risk probability ${pct(result.probability)}, threshold ${pct(result.cutoff)}`);
  $("threshold").textContent = `Threshold ${pct(result.cutoff)}`;
  $("decision-note").textContent = high
    ? "Your inputs raised a High Risk flag. Take a closer look at the signals below and make recovery part of your next-session plan."
    : "Your inputs fall in the Low Risk category. Keep recovery in your routine and use this check-in alongside how you feel.";
  if (result.outside_study_range?.length) {
    $("decision-note").textContent += " Some values are outside the observed study range; this estimate may be less reliable for those inputs.";
  }
  const largest = Math.max(...result.factors.map(f => Math.abs(f.shap)), 0.001);
  $("factors").replaceChildren(...result.factors.map(factor => {
    const row = document.createElement("div");
    row.className = `factor-row ${factor.shap > 0 ? "up" : "down"}`;
    const name = document.createElement("strong");
    name.textContent = label(factor.feature);
    const entered = document.createElement("small");
    entered.textContent = `Entered: ${factor.value}`;
    name.append(entered);
    const bar = document.createElement("div");
    bar.className = "factor-bar";
    const fill = document.createElement("span");
    fill.style.width = `${Math.abs(factor.shap) / largest * 100}%`;
    bar.append(fill);
    const value = document.createElement("span");
    value.textContent = factor.shap > 0 ? "↗ Raises estimate" : factor.shap < 0 ? "↘ Lowers estimate" : "No contribution";
    row.title = `${label(factor.feature)} ${factor.direction} High Risk; SHAP contribution ${factor.shap.toFixed(4)} raw log-odds.`;
    row.append(name, bar, value);
    return row;
  }));
  $("explanation-text").textContent = "Aura is preparing your explanation and next steps…";
  $("suggestions").replaceChildren();
  $("suggestions").hidden = true;
  $("explanation-source").textContent = "Aura assist · private, on-device guidance";
  $("explain").disabled = true;
}

async function predict() {
  if (!$("session-form").reportValidity()) return;
  const version = ++revision;
  const features = Object.fromEntries(schema.fields.map(f => [f.name, $("session-form").elements.namedItem(f.name).valueAsNumber]));
  latestFeatures = null;
  $("predict").disabled = true;
  $("explain").disabled = true;
  $("form-status").textContent = "Reading your session signals…";
  $("form-status").className = "form-status";
  try {
    const result = await request("/api/demo/predict", { features });
    if (version !== revision) return;
    latestFeatures = features;
    render(result);
    $("form-status").textContent = "You’re checked in. Your outlook is ready.";
    void explainPrediction();
  } catch (error) {
    if (version !== revision) return;
    $("form-status").textContent = error.message;
    $("form-status").className = "form-status error";
    $("result").hidden = true;
    $("empty-result").hidden = false;
  } finally {
    $("predict").disabled = false;
  }
}

$("session-form").addEventListener("input", invalidate);
$("session-form").addEventListener("submit", event => { event.preventDefault(); predict(); });
for (const [id, name] of [["preset-low", "Low Risk"], ["preset-high", "High Risk"]]) {
  $(id).addEventListener("click", () => {
    invalidate();
    for (const [feature, value] of Object.entries(schema.presets[name])) setFeatureValue(feature, value);
    predict();
  });
}

async function explainPrediction() {
  if (!latestFeatures || explainingRevision === revision) return;
  const version = revision;
  const features = latestFeatures;
  explainingRevision = version;
  $("explain").disabled = true;
  $("explain").textContent = "Writing guidance…";
  $("explanation-text").textContent = "Aura is looking at your biggest signals and putting together your next steps…";
  try {
    const explanation = await request("/api/demo/explain", { features });
    if (version !== revision) return;
    $("explanation-text").textContent = explanation.text;
    $("suggestions").replaceChildren(...explanation.suggestions.map((suggestion, index) => {
      const row = document.createElement("div");
      row.className = "next-step";
      const number = document.createElement("span");
      number.textContent = `0${index + 1}`;
      const body = document.createElement("div");
      const title = document.createElement("h4");
      title.textContent = suggestion.title;
      const text = document.createElement("p");
      text.textContent = suggestion.text;
      body.append(title, text);
      row.append(number, body);
      return row;
    }));
    $("suggestions").hidden = false;
    $("explanation-source").textContent = "AI explanation + general training suggestions. Changes to your inputs do not guarantee a change in injury risk.";
    $("llm-status").textContent = "● On-device guidance ready";
    $("explain").textContent = "Refresh guidance ↻";
  } catch (error) {
    if (version !== revision) return;
    $("explanation-text").textContent = error.message;
    $("explanation-source").textContent = "Your check-in and contributing signals above are still available.";
    $("explain").textContent = "Retry guidance ↻";
  } finally {
    if (version === revision) {
      explainingRevision = null;
      $("explain").disabled = !latestFeatures;
    }
  }
}

$("explain").addEventListener("click", explainPrediction);

async function initialize() {
  try {
    schema = await request("/api/demo");
    $("llm-status").textContent = schema.llm.ready ? "● On-device guidance ready" : "○ Restart with demo.py for Aura assist";
    $("feature-inputs").replaceChildren(...schema.fields.map(field => {
      const wrapper = document.createElement("div");
      wrapper.className = "feature-field";
      const title = document.createElement("label");
      title.htmlFor = `${field.name}-value`;
      title.textContent = label(field.name);
      const input = document.createElement("input");
      Object.assign(input, { type: "number", id: title.htmlFor, name: field.name,
        step: "any", min: field.minimum, required: true, value: Number(field.median.toFixed(2)) });
      if (field.maximum !== null) input.max = field.maximum;
      const shell = document.createElement("div");
      shell.className = "input-shell";
      const unit = document.createElement("span");
      unit.textContent = units[field.name];
      shell.append(input, unit);
      const hint = document.createElement("small");
      wrapper.append(title, shell);
      if (field.maximum !== null) {
        const slider = document.createElement("input");
        Object.assign(slider, { type: "range", id: `${field.name}-slider`,
          min: field.minimum, max: field.maximum, step: "any", value: input.value });
        slider.dataset.feature = field.name;
        slider.setAttribute("aria-label", `${label(field.name)} slider`);
        slider.setAttribute("aria-controls", input.id);
        input.setAttribute("aria-controls", slider.id);
        slider.addEventListener("input", () => {
          const value = Number(slider.valueAsNumber.toFixed(2));
          slider.value = value;
          input.value = value;
          paintSlider(slider);
        });
        input.addEventListener("input", () => {
          if (input.value !== "" && input.validity.valid) {
            slider.value = input.value;
            paintSlider(slider);
          }
        });
        paintSlider(slider);
        const scale = document.createElement("div");
        scale.className = "slider-scale";
        for (const limit of [field.minimum, field.maximum]) {
          const endpoint = document.createElement("span");
          endpoint.textContent = limit;
          scale.append(endpoint);
        }
        wrapper.append(slider, scale);
      } else {
        hint.textContent = "0 or higher · no fixed upper limit";
        wrapper.append(hint);
      }
      return wrapper;
    }));
    for (const id of ["preset-low", "preset-high", "predict"]) $(id).disabled = false;
    $("form-status").textContent = "Starting values use study medians. Adjust them for your session or load an example.";
  } catch (error) {
    $("form-status").textContent = error.message;
    $("form-status").className = "form-status error";
  }
}
initialize();
