export async function photoData(file) {
  if (!file) return null;
  if (file.size > 8 * 1024 * 1024) throw new Error("Choose a photo smaller than 8 MB.");
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) throw new Error("Choose a JPEG, PNG or WebP photo.");
  const bitmap = await createImageBitmap(file);
  try {
    const canvas = document.createElement("canvas");
    const scale = Math.min(1, 512 / Math.max(bitmap.width, bitmap.height));
    canvas.width = Math.max(1, Math.round(bitmap.width * scale));
    canvas.height = Math.max(1, Math.round(bitmap.height * scale));
    canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.85);
  } finally { bitmap.close(); }
}

export function setupPeople({$, state, account, api, status, element, fillSelect, loadRecords, showVideo, renderAnalysis, refreshHistory, fillHistoryRecords}) {
  const sessions = new Map();
  const monitor = $("monitor"), historyPanel = $("history");
  monitor.classList.remove("view"); historyPanel.classList.remove("view");
  $("elder-analysis-slot").append(monitor);
  $("elder-history-slot").append(historyPanel);
  monitor.querySelector(".page-heading").hidden = true;
  historyPanel.querySelector(".page-heading").hidden = true;
  $("history-form").hidden = true;
  $("manual-profile").closest("label").hidden = true;
  monitor.hidden = historyPanel.hidden = false;
  $("live").classList.remove("view");
  $("elder-live-slot").append($("live"));
  $("live").hidden = false;
  let photoVersion = 0, previewGeneration = 0;
  const initials = name => name.trim().split(/\s+/).slice(0, 2).map(part => part[0]).join("").toUpperCase();

  function avatar(target, profile) {
    target.replaceChildren();
    target.textContent = initials(profile.full_name);
    target.style.setProperty("--avatar-hue", String((profile.id * 47 + 150) % 360));
    if (profile.face_image_path?.startsWith("/profiles/")) {
      const image = element("img"); image.alt = "";
      image.src = profile.face_image_path + "?v=" + photoVersion;
      image.onerror = () => image.remove();
      target.append(image);
    }
  }

  function render() {
    const query = $("elder-search").value.trim().toLocaleLowerCase();
    const profiles = state.profiles.filter(p => p.full_name.toLocaleLowerCase().includes(query));
    $("elder-total").textContent = state.profiles.length + (state.profiles.length === 1 ? " elder in your care" : " elders in your care");
    $("elder-cards").replaceChildren(...profiles.map(profile => {
      const card = element("a", undefined, "resident-card card");
      card.href = "#elder/" + profile.id + "/analysis";
      const portrait = element("div", undefined, "avatar"); avatar(portrait, profile);
      const place = state.locations.find(p => p.id === profile.location_id)?.name || "";
      card.append(portrait, element("h2", profile.full_name), element("p", profile.age == null ? "Age not provided" : "Age " + profile.age, "muted"), element("span", place, "resident-location"), element("span", "Open care space", "card-link"));
      return card;
    }));
    if (!profiles.length) {
      const empty = element("div", undefined, "directory-empty card");
      empty.append(element("h2", query ? "No matching elders" : "Your care circle starts here"), element("p", query ? "Try another name." : "Add an elder to give them a personal space for video review and fall history.", "muted"));
      if (!query) { const button = element("button", "Add your first elder"); button.type = "button"; button.onclick = openDialog; empty.append(button); }
      $("elder-cards").append(empty);
    }
  }

  function openDialog() {
    $("profile-form").reset();
    $("new-avatar").textContent = "+";
    status("profile-status");
    fillSelect($("profile-location"), state.locations, "name", "Choose a location");
    if (state.locations.length === 1) $("profile-location").value = state.locations[0].id;
    $("profile-location").closest("label").hidden = state.locations.length === 1;
    $("elder-dialog").showModal();
    $("profile-form").elements.full_name.focus();
  }
  $("add-elder").onclick = openDialog;
  $("close-elder-dialog").onclick = () => $("elder-dialog").close();
  $("elder-search").oninput = render;
  $("new-elder-photo").onchange = async event => {
    const version = ++previewGeneration;
    try {
      const data = await photoData(event.target.files[0]);
      if (version !== previewGeneration) return;
      $("new-avatar").textContent = "+";
      if (data) { const image = element("img"); image.alt = "Selected profile photo"; image.src = data; $("new-avatar").append(image); }
      status("profile-status");
    } catch (error) { event.target.value = ""; status("profile-status", error.message, true); }
  };
  $("elder-photo").onchange = async event => {
    const personId = state.elderId;
    if (!event.target.files.length) return;
    event.target.disabled = true;
    try {
      await api("/profiles/" + personId + "/photo", {method: "PUT", headers: {"Content-Type": "application/json"}, body: JSON.stringify({avatar_data: await photoData(event.target.files[0])})});
      photoVersion++;
      await loadRecords();
      if (state.elderId === personId) status("elder-status", "Profile photo updated.");
    } catch (error) { if (state.elderId === personId) status("elder-status", error.message, true); }
    finally { event.target.value = ""; event.target.disabled = false; }
  };

  function selectElder(profile) {
    if (state.elderId !== profile.id) {
      if (state.elderId) sessions.set(state.elderId, {file: state.file, report: state.report, recorded: !$("download-recording").hidden, message: $("analysis-status").textContent});
      $("preview").pause();
      const saved = sessions.get(profile.id);
      $("live-events").replaceChildren();
      status("live-status", "Camera is off. Frames are processed on your server and are not saved.");
      state.elderId = profile.id;
      state.file = null; state.report = null;
      if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
      state.previewUrl = null;
      $("preview").removeAttribute("src"); $("preview").load(); $("preview").hidden = true;
      $("preview-empty").hidden = false; $("download-recording").hidden = true;
      $("analyze-button").disabled = true; $("file-name").textContent = "Up to 100 MB";
      $("source-status").textContent = "No video";
      status("analysis-status"); status("elder-status"); status("manual-status");
      if (saved?.file) showVideo(saved.file, saved.recorded);
      state.report = saved?.report || null;
      if (saved?.message) status("analysis-status", saved.message);
      renderAnalysis();
    }
    avatar($("elder-avatar"), profile);
    $("elder-name").textContent = profile.full_name;
    const place = state.locations.find(p => p.id === profile.location_id)?.name || "";
    $("elder-meta").textContent = (profile.age == null ? "" : "Age " + profile.age + " · ") + place;
    $("elder-contact").textContent = profile.emergency_contact_name ? "Emergency contact: " + profile.emergency_contact_name + (profile.emergency_contact_phone ? " · " + profile.emergency_contact_phone : "") : "No emergency contact added";
    $("elder-back").hidden = account.role === "guardian" && state.profiles.length === 1;
    $("elder-analysis-tab").href = "#elder/" + profile.id + "/analysis";
    $("elder-live-tab").href = "#elder/" + profile.id + "/live";
    $("live-profile-description").textContent = "Live monitoring for " + profile.full_name + ". Keep only this person in view. Detected falls are saved to their fall history.";
    $("elder-history-tab").href = "#elder/" + profile.id + "/history";
    $("history-group").value = "person"; fillHistoryRecords(); $("history-record").value = profile.id;
    fillSelect($("manual-profile"), [profile], "full_name"); $("manual-profile").value = profile.id;
  }

  function route(requested) {
    if (requested === "fall-detection") {
      state.elderId = null;
      $("detection-monitor-slot").append(monitor);
      monitor.hidden = false;
      renderAnalysis();
      return "fall-detection";
    }
    let match = /^elder\/(\d+)\/(analysis|live|history)$/.exec(requested);
    if (["", "overview", "monitor", "history"].includes(requested) && account.role === "guardian" && state.profiles.length === 1) {
      const tab = requested === "history" ? "history" : "analysis";
      const next = "elder/" + state.profiles[0].id + "/" + tab;
      window.history.replaceState(null, "", "#" + next); match = /^elder\/(\d+)\/(analysis|live|history)$/.exec(next);
    }
    if (match) {
      const profile = state.profiles.find(p => p.id === Number(match[1]));
      if (profile) {
        $("elder-analysis-slot").append(monitor);
        selectElder(profile);
        const history = match[2] === "history";
        for (const tab of ["analysis", "live", "history"]) {
          $("elder-" + tab + "-slot").hidden = match[2] !== tab;
          $("elder-" + tab + "-tab").setAttribute("aria-current", match[2] === tab ? "page" : "false");
        }
        if (match[2] === "live") $("preview").pause();
        if (history) { $("preview").pause(); refreshHistory(); }
        return "elder";
      }
      status("directory-status", "That elder profile is not available in your account.", true);
      window.history.replaceState(null, "", "#overview");
    }
    $("preview").pause();
    return ["people", "care", "fall-detection"].includes(requested) ? requested : "overview";
  }
  return {render, route};
}
