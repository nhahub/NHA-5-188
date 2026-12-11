import { setupPeople, photoData } from "./people.js?v=3";
import { setupLive } from "./live.js";
let account;
try {
  const response = await fetch("/auth/me");
  if (!response.ok) throw new Error("Sign in required");
  account = await response.json();
} catch {
  location.replace("./signin.html");
  throw new Error("Sign in required");
}
import { setupCare } from "./care.js?v=3";

const $ = (id) => document.getElementById(id);
const state = { locations: [], profiles: [], file: null, report: null, camera: null, previewUrl: null };
const labels = { fall_detected: "Fall detected", no_fall: "No fall", unknown: "Unknown", sent: "Delivered", pending: "Pending", not_required: "Not required" };
const formatScore = (value) => value == null ? "—" : new Intl.NumberFormat(undefined, {style: "percent", maximumFractionDigits: 1}).format(value);
const formatTime = (value) => new Date(/(?:Z|[+-]\d\d:\d\d)$/.test(value) ? value : value + "Z").toLocaleString("en-GB", {day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit", hour12: false});

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (className) node.className = className;
  return node;
}

function status(id, message = "", error = false) {
  const node = $(id);
  node.textContent = message;
  node.classList.toggle("error", error);
}

async function request(path, options) {
  const response = await fetch(path, options);
  if (response.status === 401) { window.dispatchEvent(new Event("session-ended")); location.replace("./signin.html"); }
  if (!response.ok) {
    const data = await response.json().catch(() => null);
    const detail = data?.detail;
    const message = Array.isArray(detail)
      ? detail.map(({loc, msg}) => loc.slice(1).join(".") + " " + msg).join(". ")
      : detail;
    throw new Error(message || "Request failed (" + response.status + ").");
  }
  return response;
}

async function api(path, options) {
  const response = await request(path, options);
  return response.status === 204 ? null : response.json();
}

const post = (path, value) => api(path, {
  method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(value),
});

function submit(id, statusId, handler) {
  const form = $(id);
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = event.submitter || Array.from(form.elements).find((control) => control.type === "submit");
    if (button.disabled) return;
    const payload = Object.fromEntries(new FormData(form));
    button.disabled = true;
    status(statusId);
    try {
      await handler(payload, form);
    } catch (error) {
      status(statusId, error.message, true);
    } finally {
      button.disabled = false;
    }
  });
}

function fillSelect(select, records, name, prompt = "Choose a record") {
  const previous = select.value;
  select.replaceChildren(new Option(prompt, ""));
  for (const record of records) select.append(new Option(record[name], record.id));
  if (records.some(({id}) => String(id) === previous)) select.value = previous;
}

function renderRecords() {
  people.render();
  $("location-list").replaceChildren(...state.locations.map(({id, name, location_type}) =>
    element("li", name + " · " + (location_type === "home" ? "Home" : "Nursing home") + " · ID " + id)));
  $("profile-list").replaceChildren(...state.profiles.map(profile => {
    const row = element("li");
    const link = element("a", profile.full_name);
    link.href = "#resident?resident=" + profile.id + "&location=" + profile.location_id;
    row.append(link, " - " + (state.locations.find(loc => loc.id === profile.location_id)?.name || "") + (profile.age != null ? " - Age " + profile.age : ""));
    return row;
  }));
  if (!state.locations.length) $("location-list").append(element("li", "No locations yet.", "muted"));
  if (!state.profiles.length) $("profile-list").append(element("li", "No profiles yet.", "muted"));
  fillSelect($("profile-location"), state.locations, "name", "Choose a location");
  $("profile-location").value = sessionStorage.getItem("workspace-location") || "";
  fillSelect($("manual-profile"), state.profiles, "full_name", "Choose a profile");
  fillHistoryRecords();
  updateCareChoices();
  for (const select of document.querySelectorAll(".event-profile:enabled")) {
    const subject = state.profiles.find(p => p.id === state.elderId);
    fillSelect(select, subject ? [subject] : state.profiles, "full_name", "Choose a profile");
    if (subject) select.value = subject.id;
  }
}

async function loadRecords() {
  const [locations, profiles] = await Promise.all([api("/locations"), api("/profiles")]);
  const setting = sessionStorage.getItem("care-setting");
  const workspaceId = sessionStorage.getItem("workspace-location");
  state.locations = locations.filter(loc => loc.location_type === setting && String(loc.id) === workspaceId);
  state.profiles = profiles.filter(p => state.locations.some(loc => loc.id === p.location_id));
  const type = $("location-form").elements.location_type;
  type.value = setting || "home";
  for (const option of type.options) option.disabled = option.value !== type.value;
  renderRecords();
  state.loaded = true;
  navigate();
}

function fillHistoryRecords() {
  if ($("history-group").value === "person") {
    fillSelect($("history-record"), state.profiles, "full_name", "Choose a profile");
  } else {
    fillSelect($("history-record"), state.locations, "name", "Choose a location");
  }
}

submit("location-form", "location-status", async (data, form) => {
  await post("/locations", {...data, name: data.name.trim(), address: data.address.trim() || null});
  form.reset();
  status("location-status", "Location added.");
  await loadRecords();
});

async function readProfilePhoto(file) {
  if (!file || !file.size) return null;
  if (file.size > 500 * 1024 || !["image/png", "image/jpeg", "image/webp"].includes(file.type)) throw Error("Choose a PNG, JPEG or WebP photo under 500 KB.");
  return new Promise((resolve, reject) => { const reader = new FileReader(); reader.onload = () => resolve(reader.result); reader.onerror = () => reject(Error("Could not read the photo.")); reader.readAsDataURL(file); });
}
submit("profile-form", "profile-status", async (data, form) => {
  const photo = await readProfilePhoto(form.elements.photo.files[0]);
  if (photo) {
    const schema = await api("/openapi.json");
    if (!schema.components?.schemas?.ProfileCreate?.properties?.face_image_path) throw Error("Restart the RAFIQ server to enable profile photos, then try again.");
  }
  await post("/profiles", {
    face_image_path: photo, full_name: data.full_name.trim(), location_id: Number(data.location_id),
    age: data.age ? Number(data.age) : null,
    emergency_contact_name: data.emergency_contact_name.trim() || null,
    emergency_contact_phone: data.emergency_contact_phone.trim() || null,
  });
  form.reset();
  status("profile-status", "Resident added.");
  await loadRecords();
  $("resident-add").open = false;
});

for (const name of ["residents", "contacts"]) {
  $(name + "-tab").addEventListener("click", () => {
    for (const tab of ["residents", "contacts"]) {
      const active = tab === name;
      $(tab + "-tab").setAttribute("aria-selected", String(active));
      $(tab + "-panel").hidden = !active;
    }
  });
}

let faceUrl;
submit("face-form", "face-status", async (_, form) => {
  $("face-image").hidden = true;
  status("face-status", "Checking the reference photos…");
  const response = await request("/vision/face-preview", {method: "POST", body: new FormData(form)});
  if (faceUrl) URL.revokeObjectURL(faceUrl);
  faceUrl = URL.createObjectURL(await response.blob());
  $("face-image").src = faceUrl;
  $("face-image").hidden = false;
  const count = Number(response.headers.get("X-Faces-Detected"));
  status("face-status", count ? count + (count === 1 ? " face detected." : " faces detected.") : "No face detected in the photo.");
});

let historyRequest = 0;
async function refreshHistory() {
  const generation = ++historyRequest;
  const group = $("history-group").value;
  const id = $("history-record").value;
  $("history-results").replaceChildren();
  status("history-status", id ? "Loading events…" : "Choose a record to view its events.");
  if (!id) return;
  try {
    const events = await api("/history/" + group + "/" + id);
    if (generation !== historyRequest) return;
    for (const event of events) {
      const row = element("tr");
      const name = state.profiles.find(({id}) => id === event.person_id)?.full_name ||
        (event.person_id == null ? "Unconfirmed resident" : "Profile " + event.person_id);
      ["Time", "Person", "Event", "Score"].forEach((heading, index) => {
        const cell = element("td", [formatTime(event.occurred_at), name, labels[event.event_type], formatScore(event.confidence)][index]);
        cell.dataset.label = heading;
        if (event.event_type === "fall_detected" && heading === "Event") cell.className = "event-fall";
        row.append(cell);
      });
      const delivery = element("td");
      delivery.dataset.label = "Alert delivery";
      delivery.append(element("span", labels[event.alert_status] || event.alert_status,
        "badge" + (event.alert_status === "sent" ? " good" : event.alert_status === "pending" ? " warn" : "")));
      row.append(delivery);
      $("history-results").append(row);
    }
    const falls = events.filter(({event_type}) => event_type === "fall_detected").length;
    status("history-status", events.length ? falls + (falls === 1 ? " fall" : " falls") + " · " + events.length + " total events" : "No saved events for this record.");
  } catch (error) {
    if (generation === historyRequest) status("history-status", error.message, true);
  }
}
$("history-group").addEventListener("change", () => {
  $("history-record").value = "";
  fillHistoryRecords();
  refreshHistory();
});
$("history-record").addEventListener("change", refreshHistory);
submit("history-form", "history-status", refreshHistory);
submit("manual-form", "manual-status", async (data, form) => {
  await post("/history/events", {...data, person_id: Number(data.person_id), source: "manual", notes: data.notes.trim() || null});
  status("manual-status", "Event saved.");
  form.reset();
  $("manual-profile").value = state.elderId || "";
  $("history-group").value = "person";
  fillHistoryRecords();
  $("history-record").value = data.person_id;
  await refreshHistory();
});

function showVideo(file, recorded = false) {
  state.file = file;
  state.report = null;
  $("preview").srcObject = null;
  $("preview").controls = true;
  $("preview").muted = false;
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = URL.createObjectURL(file);
  const download = $("download-recording");
  download.hidden = !recorded;
  download.href = state.previewUrl;
  download.download = file.name;
  $("preview").src = state.previewUrl;
  $("preview").hidden = false;
  $("preview-empty").hidden = true;
  $("source-status").textContent = "Ready";
  $("file-name").textContent = file.name;
  $("analyze-button").disabled = file.size > 100 * 1024 * 1024;
  status("analysis-status", $("analyze-button").disabled ? "Choose a video under 100 MB." : "", $("analyze-button").disabled);
  renderAnalysis();
}

$("video-input").addEventListener("change", ({target}) => {
  if (target.files.length) showVideo(target.files[0]);
  target.value = "";
});

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
    throw new Error("Webcam recording requires a supported browser on localhost or HTTPS.");
  }
  const stream = await navigator.mediaDevices.getUserMedia({video: true, audio: false});
  const chunks = [];
  let recorder;
  try {
    const mimeType = ["video/webm;codecs=vp8", "video/webm", "video/mp4"].find((type) => MediaRecorder.isTypeSupported(type));
    recorder = mimeType ? new MediaRecorder(stream, {mimeType}) : new MediaRecorder(stream);
    recorder.start(1000);
  } catch (error) {
    stream.getTracks().forEach((track) => track.stop());
    throw error;
  }
  state.camera = recorder;
  $("preview").srcObject = stream;
  $("preview").muted = true;
  $("preview").controls = false;
  $("preview").hidden = false;
  $("preview-empty").hidden = true;
  $("preview").play().catch(() => {});
  $("video-input").disabled = true;
  $("analyze-button").disabled = true;
  $("camera-button").textContent = "Stop recording";
  $("source-status").textContent = "Recording";
  status("analysis-status", "Recording webcam video.");
  let bytes = 0;
  let recordingError = "";
  const stop = () => { if (recorder.state !== "inactive") recorder.stop(); };
  const timer = setTimeout(stop, 120_000);
  recorder.addEventListener("dataavailable", ({data}) => {
    if (!data.size) return;
    chunks.push(data);
    bytes += data.size;
    if (bytes >= 95 * 1024 * 1024) stop();
  });
  recorder.addEventListener("error", (event) => {
    recordingError = event.error?.message || "The browser could not encode the recording.";
    stop();
  });
  recorder.addEventListener("stop", () => {
    clearTimeout(timer);
    stream.getTracks().forEach((track) => track.stop());
    state.camera = null;
    $("video-input").disabled = false;
    $("camera-button").textContent = "Record webcam";
    if (chunks.length && !recordingError) {
      const type = recorder.mimeType.split(";")[0] || "video/webm";
      showVideo(new File(chunks, type === "video/mp4" ? "webcam.mp4" : "webcam.webm", {type}), true);
    } else {
      $("preview").srcObject = null;
      $("preview").controls = true;
      $("preview").muted = false;
      $("preview").hidden = !state.file;
      $("preview-empty").hidden = Boolean(state.file);
      $("source-status").textContent = state.file ? "Ready" : "No video";
      $("analyze-button").disabled = !state.file || state.file.size > 100 * 1024 * 1024;
      status("analysis-status", recordingError || "No webcam video was captured.", true);
    }
  });
}

$("camera-button").addEventListener("click", async () => {
  if (state.camera) {
    if (state.camera.state !== "inactive") state.camera.stop();
    return;
  }
  $("camera-button").disabled = true;
  try {
    await startCamera();
  } catch (error) {
    status("analysis-status", "Could not start the webcam. " + error.message, true);
  } finally {
    $("camera-button").disabled = false;
  }
});
window.addEventListener("pagehide", () => {
  if (state.camera?.state === "recording") state.camera.stop();
  $("preview").srcObject?.getTracks().forEach((track) => track.stop());
});

submit("analysis-form", "analysis-status", async () => {
  if (!state.file) return;
  state.analyzing = true;
  $("video-input").disabled = true;
  $("camera-button").disabled = true;
  state.report = null;
  renderAnalysis();
  $("source-status").textContent = "Analyzing";
  $("analyze-button").textContent = "Analyzing…";
  status("analysis-status", "Analyzing video. Longer clips may take several minutes.");
  const data = new FormData();
  data.append("file", state.file);
  let analyzing = true;
  const pollProgress = setInterval(async () => {
    try {
      const progress = await api("/video/progress");
      if (!analyzing || !progress.running || !progress.frames) return;
      const total = progress.total ? " of " + progress.total : "";
      const message = "Analyzing " + progress.frames + total + " frames";
      $("source-status").textContent = message;
      status("analysis-status", message + ".");
    } catch {
      // A progress request failure does not cancel the upload.
    }
  }, 1500);
  try {
    state.report = await api("/video/analyze?mode=" + ($("method").value === "hybrid-fast" ? "hybrid&fast=true" : $("method").value), {method: "POST", body: data});
    renderAnalysis();
    const usable = state.report.mode === "stage4" ? state.report.windows_scored : state.report.frames_with_pose;
    const seconds = state.report.processing_seconds;
    const coverage = state.report.frames_with_pose + " of " + state.report.frames + " frames had usable pose data. " + (state.report.warnings || []).join(" ");
    const incomplete = state.report.mode === "stage4" && !usable
      ? "Stage 4 had no usable 30-frame windows. " : "No usable pose data was scored. ";
    status("analysis-status", usable ? "Analysis finished. " + coverage + " Processed in " + seconds.toFixed(1) + " s." :
      incomplete + coverage, !usable);
  } finally {
    analyzing = false;
    state.analyzing = false;
    clearInterval(pollProgress);
    $("video-input").disabled = false;
    $("camera-button").disabled = false;
    $("source-status").textContent = state.report ? "Analyzed" : "Ready";
    $("analyze-button").textContent = "Analyze video";
  }
});

function renderAnalysis() {
  const report = state.report;
  $("frame-count").textContent = report?.frames ?? "—";
  $("window-count").textContent = report?.windows_scored ?? "—";
  $("event-count").textContent = report?.events.length ?? "—";
  const list = $("detected-events");
  list.replaceChildren();
  const detected = report?.events.map((event) => ({...event, review: false})) || [];
  const candidates = report?.review_candidates?.map((event) => ({...event, review: true})) || [];
  $("review-count").hidden = !candidates.length;
  $("review-count").textContent = candidates.length + " to review";
  if (!detected.length && !candidates.length) {
    const usable = report?.mode === "stage4" ? report.windows_scored : report?.frames_with_pose;
    const message = !report ? "Events will appear here after analysis." :
      usable ? "No fall events detected in this recording." : "No pose result to review.";
    const empty = element("div", undefined, "empty-state");
    empty.append(element("span", "", "empty-mark"), element("p", message, "muted"));
    list.append(empty);
    return;
  }
  if (candidates.length) {
    list.append(element("p", "Possible falls are flagged for review. Confirm only after watching the video.", "muted"));
  }
  [...detected, ...candidates].sort((a, b) => a.seconds - b.seconds).forEach((event) => {
    const entry = element("article", undefined, "event-item");
    const meta = element("div", undefined, "event-meta");
    meta.append(element("strong", event.review ? "Possible fall · Review" : "Fall detected", event.review ? "event-title review" : "event-title"),
      element("span", "Track " + event.track_id, "badge"));
    if (event.fall_score != null) meta.append(element("span", formatScore(event.fall_score) + " score", "badge"));
    if (event.fallen_score != null) meta.append(element("span", formatScore(event.fallen_score) + " fallen-posture score", "badge"));
    const seek = element("button", "Jump to " + event.seconds.toFixed(2) + " s", "secondary");
    seek.type = "button";
    seek.addEventListener("click", () => {
      if ($("preview").readyState) $("preview").currentTime = event.seconds;
      else result.textContent = "This browser cannot seek in the uploaded video.";
    });
    const select = element("select", undefined, "event-profile");
    const label = element("label", "Which resident is this?");
    const subject = state.profiles.find(p => p.id === state.elderId);
    fillSelect(select, subject ? [subject] : state.profiles, "full_name", "Choose a profile");
    if (subject) select.value = subject.id;
    label.textContent = subject ? "Confirm this tracked person is " + subject.full_name : "Which resident is this?";
    label.append(select);
    const save = element("button", event.review ? "Confirm fall and save" : "Save to history");
    save.type = "button";
    const result = element("p", "", "status");
    result.setAttribute("role", "status");
    save.addEventListener("click", async () => {
      if (!select.value) {
        result.textContent = "Choose the profile that matches this track.";
        select.focus();
        return;
      }
      save.disabled = true;
      select.disabled = true;
      try {
        await post("/history/events", {
          person_id: Number(select.value), event_type: "fall_detected", source: event.review ? "manual" : "model",
          confidence: event.fall_score ?? null,
          notes: (event.review ? "Confirmed after rapid-drop review" : report.method)
            + ", track " + event.track_id + ", video time " + event.seconds.toFixed(2) + " s",
        });
        save.textContent = "Saved to history";
        result.textContent = "Alert queued for delivery.";
      } catch (error) {
        result.textContent = error.message;
        save.disabled = false;
        select.disabled = false;
      }
    });
    entry.append(meta);
    if (event.image_jpeg) {
      const image = element("img", undefined, "event-image");
      image.src = "data:image/jpeg;base64," + event.image_jpeg;
      image.alt = "Detected person marked as track " + event.track_id;
      entry.append(image);
    }
    entry.append(seek, label, save, result);
    list.append(entry);
  });
}

$("feature-file").addEventListener("change", async ({target}) => {
  try {
    if (target.files.length) $("feature-json").value = await target.files[0].text();
  } catch (error) {
    status("features-status", error.message, true);
  }
  target.value = "";
});
submit("features-form", "features-status", async () => {
  $("feature-result").hidden = true;
  let data;
  try {
    data = JSON.parse($("feature-json").value);
  } catch {
    throw new Error("Enter valid JSON.");
  }
  if (!data || typeof data !== "object" || Array.isArray(data)) throw new Error("Enter a JSON object with named features.");
  const result = await post("/predict", {features: data.features || data});
  $("feature-result").textContent = result.prediction + " · Fall score " + formatScore(result.fall_score)
    + " · Threshold " + formatScore(result.threshold) + " · " + result.model_version
    + (result.fallen_score == null ? "" : " · Fallen-posture score " + formatScore(result.fallen_score));
  $("feature-result").hidden = false;
});

const updateCareChoices = setupCare({$, state, api, post, submit, status, fillSelect, element, formatTime, labels});

const people = setupPeople({$, state, account, api, status, element, fillSelect, loadRecords, showVideo, renderAnalysis, refreshHistory, fillHistoryRecords});
let lastRoute = "";
function navigate() {
  if (!state.loaded) return;
  const requested = location.hash.slice(1);
  if ((state.analyzing || state.camera) && requested !== lastRoute) {
    history.replaceState(null, "", "#" + lastRoute);
    status("analysis-status", "Finish the current analysis or stop recording before leaving this elder's space.", true);
    return;
  }
  const page = requested.split("?")[0];
  let active;
  if (page === "resident") {
    const params = new URLSearchParams(requested.split("?")[1] || "");
    const person = state.profiles.find(profile => String(profile.id) === params.get("resident") && String(profile.location_id) === params.get("location"));
    if (person) {
      const url = "./medical.html?resident=" + person.id + "&location=" + person.location_id + "&embedded=1";
      if ($("resident-frame").getAttribute("src") !== url) $("resident-frame").setAttribute("src", url);
    }
    active = "resident";
  } else active = people.route(requested);
  lastRoute = requested;
  for (const section of document.querySelectorAll(".workspace > .view")) section.hidden = section.id !== active;
  for (const link of document.querySelectorAll(".sidebar nav a, .sidebar-foot a")) {
    if (link.hash === "#" + active || (active === "elder" && link.hash === "#fall-detection") || (active === "resident" && link.hash === "#people")) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (active === "care") updateCareChoices();
}
let chosenSetting = "";
let existingLocations = [];
function showEntrance() {
  document.body.classList.add("locked");
  $("entrance").hidden = false;
  $("choose-setting").hidden = false;
  $("setup-setting").hidden = true;
}
async function enterWorkspace(id) {
  sessionStorage.setItem("care-setting", chosenSetting);
  sessionStorage.setItem("workspace-location", id);
  const selected = existingLocations.find(item => String(item.id) === String(id));
  $("workspace-name").textContent = selected?.name || "Workspace";
  if (!location.hash || !["#monitor", "#people", "#care", "#history", "#fall-detection", "#resident"].includes(location.hash.split("?")[0])) location.hash = "fall-detection";
  await loadRecords();
  navigate();
  if (!state.locations.some(item => String(item.id) === String(id))) throw Error("This workspace is unavailable. Please select your location again.");
  localStorage.setItem("rafiq-workspace-" + account.id, String(id));
  $("profile-location").value = id;
  document.body.classList.remove("locked");
  $("entrance").hidden = true;
}
async function chooseSetting(setting) {
  chosenSetting = setting;
  $("choose-setting").hidden = true;
  $("setup-setting").hidden = false;
  $("setup-title").textContent = chosenSetting === "nursing_home" ? "Set up your nursing home." : "Set up your home.";
  try {
    existingLocations = (await api("/locations")).filter(item => item.location_type === chosenSetting);
    fillSelect($("existing-location"), existingLocations, "name", "Choose a location");
    $("existing-wrap").hidden = !existingLocations.length;
  } catch (error) { status("setup-status", error.message, true); }
}
document.querySelectorAll("[data-setting]").forEach(button => button.addEventListener("click", () => chooseSetting(button.dataset.setting)));
$("back-setting").onclick = showEntrance;
$("change-setting").onclick = showEntrance;
$("enter-existing").onclick = async () => {
  if (!$("existing-location").value) return status("setup-status", "Choose a location first.", true);
  try { location.hash = "fall-detection"; await enterWorkspace($("existing-location").value); } catch (error) { status("setup-status", error.message, true); }
};
submit("setup-form", "setup-status", async (data, form) => {
  const file = form.elements.logo.files[0];
  let logo = null;
  if (file) {
    if (file.size > 500 * 1024 || !["image/png", "image/jpeg", "image/webp"].includes(file.type)) throw Error("Choose a PNG, JPEG or WebP logo under 500 KB.");
    logo = await new Promise((resolve, reject) => { const reader = new FileReader(); reader.onload = () => resolve(reader.result); reader.onerror = () => reject(Error("Could not read the logo.")); reader.readAsDataURL(file); });
  }
  const location = await post("/locations", {name: data.name.trim(), location_type: chosenSetting, address: data.address.trim() || null});
  existingLocations.push(location);
  try {
    await api("/locations/" + location.id + "/workspace", {method: "PUT", headers: {"Content-Type": "application/json"}, body: JSON.stringify({location_id: location.id, logo, contact: data.contact.trim() || null, emergency_number: data.emergency_number.trim() || null})});
  } catch (error) {
    fillSelect($("existing-location"), existingLocations, "name", "Choose a location");
    $("existing-location").value = location.id;
    $("existing-wrap").hidden = false;
    throw Error("The location was created, but its extra details could not be saved. Restart the server and select it above. " + error.message);
  }
  form.reset();
  window.location.hash = "fall-detection";
  await enterWorkspace(location.id);
});
const rememberedWorkspace = localStorage.getItem("rafiq-workspace-" + account.id);
chosenSetting = account.role === "guardian" ? "home" : "nursing_home";
if (rememberedWorkspace) {
  api("/locations").then(items => {
    existingLocations = items;
    if (!items.some(item => String(item.id) === rememberedWorkspace)) throw Error("Workspace unavailable");
    return enterWorkspace(rememberedWorkspace);
  }).catch(() => chooseSetting(chosenSetting));
} else chooseSetting(chosenSetting);
window.addEventListener("message", event => {
  if (event.origin === location.origin && event.source === $("resident-frame").contentWindow && event.data?.type === "resident-updated") loadRecords().catch(() => {});
});
window.addEventListener("hashchange", navigate);
navigate();

api("/health").then(({model_loaded, video_analysis_available, face_preview_available}) => {
  const service = $("service-status");
  service.textContent = model_loaded && video_analysis_available ? "Ready"
    : model_loaded ? "Video dependencies needed" : "Stage 4 model unavailable";
  service.classList.add(model_loaded && video_analysis_available ? "good" : "warn");
  if (!model_loaded) {
    $("method").value = "rules";
    $("method").querySelector('[value="stage4"]').disabled = true;
    $("method").querySelector('[value="hybrid"]').disabled = true;
    $("method").querySelector('[value="hybrid-fast"]').disabled = true;
  }
  $("face-button").disabled = !face_preview_available;
  if (!face_preview_available) status("face-status", "Enable the optional OpenCV contrib environment to preview faces.");
}).catch(() => {
  $("service-status").textContent = "API unavailable";
  $("service-status").classList.add("warn");
});

$("account-label").textContent = account.name + " · " + (account.role === "guardian" ? "Guardian" : "Nursing home");
$("overview-title").textContent = account.role === "guardian" ? "My elders" : "Resident dashboard";
document.querySelector('nav a[href="#overview"] .nav-label').textContent = account.role === "guardian" ? "My elders" : "Residents";
document.querySelector('nav a[href="#overview"] .nav-short').textContent = account.role === "guardian" ? "Elders" : "Residents";
$("overview-description").textContent = "A personal space for everyone in your care.";
const locationType = document.querySelector('[name="location_type"]');
locationType.value = account.role === "guardian" ? "home" : "nursing_home";
for (const option of locationType.options) option.disabled = option.value !== locationType.value;
if (account.role === "guardian") {
  $("contact-role").value = "family";
  $("contact-role").dispatchEvent(new Event("change"));
}
setupLive({$, state, status});
$("signout").onclick = async () => {
  window.dispatchEvent(new Event("session-ended"));
  try { await post("/auth/signout", {}); sessionStorage.removeItem("workspace-location"); sessionStorage.removeItem("care-setting"); location.replace("./signin.html"); }
  catch (error) { alert(error.message); }
};
