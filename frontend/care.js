export function setupCare({$, state, api, post, submit, status, fillSelect, element, formatTime, labels}) {
  const location = $("care-location");
  // The workspace chosen on entry is the source of truth, not the hidden select.
  const workspaceId = () => sessionStorage.getItem("workspace-location") || "";
  const residents = () => state.profiles.filter((profile) => String(profile.location_id) === workspaceId());
  let previousEvents = "";
  let generation = 0;
  let desktopAlerts = false;
  const observed = new Map();

  $("desktop-alerts").addEventListener("click", async () => {
    try {
      desktopAlerts = typeof Notification !== "undefined" && await Notification.requestPermission() === "granted";
      status("desktop-alert-status", desktopAlerts ? "Desktop alerts are enabled while this care page stays open." :
        "Desktop alerts are unavailable. Check this browser's notification permission.", !desktopAlerts);
    } catch (error) {
      status("desktop-alert-status", error.message, true);
    }
  });

  async function refreshAlerts() {
    const id = workspaceId();
    const request = ++generation;
    if (!id) {
      status("care-status", "Choose a location to see live alerts.");
      $("camera-events").replaceChildren();
      $("care-fall-counts").replaceChildren();
      return;
    }
    try {
      const [events, counts] = await Promise.all([
        api("/care/locations/" + id + "/camera-events"),
        api("/care/locations/" + id + "/fall-counts"),
      ]);
      if (request !== generation) return;
      const latest = Math.max(0, ...events.map(({id}) => id));
      const previous = observed.get(id);
      observed.set(id, Math.max(previous ?? 0, latest));
      if (desktopAlerts && previous !== undefined) {
        for (const event of events.filter((event) => event.id > previous)) {
          try {
            const notice = new Notification("Fall detected", {body: event.notes || "Care camera"});
            notice.onclick = () => window.focus();
          } catch (error) {
            desktopAlerts = false;
            status("desktop-alert-status", error.message, true);
          }
        }
      }
      const fingerprint = id + JSON.stringify([events, counts]);
      if (fingerprint === previousEvents) return;
      previousEvents = fingerprint;
      status("care-status", events.length ? events.length + " camera alerts" : "No camera alerts yet.");
      const entries = events.map((event) => {
        const item = element("article", undefined, "camera-alert");
        const name = (id) => residents().find((resident) => resident.id === id)?.full_name;
        item.append(element("strong", "Fall · " + (event.notes || "Camera")),
          element("div", formatTime(event.occurred_at) + " · Nurse alert: " + (labels[event.alert_status] || event.alert_status), "muted"),
          element("div", name(event.person_id) || (event.suggested_person_id ?
            "Suggested resident: " + (name(event.suggested_person_id) || "Unknown") : "Resident unconfirmed")));
        if (event.family_alert_status) {
          item.append(element("div", "Family follow-up: " + (labels[event.family_alert_status] || event.family_alert_status), "muted"));
        }
        if (event.person_id == null && residents().length) {
          const form = element("form");
          const select = element("select");
          select.required = true;
          select.setAttribute("aria-label", "Resident for alert " + event.id);
          fillSelect(select, residents(), "full_name", "Choose a resident");
          if (event.suggested_person_id) select.value = event.suggested_person_id;
          const confirm = element("button", "Confirm resident");
          form.append(select, confirm);
          form.addEventListener("submit", async (e) => {
            e.preventDefault();
            confirm.disabled = true;
            try {
              await api("/care/camera-events/" + event.id + "/resident", {
                method: "PUT", headers: {"Content-Type": "application/json"},
                body: JSON.stringify({person_id: Number(select.value)}),
              });
              await refreshAlerts();
            } catch (error) {
              status("care-status", error.message, true);
              confirm.disabled = false;
            }
          });
          item.append(form);
        }
        return item;
      });
      $("camera-events").replaceChildren(...entries);
      $("care-fall-counts").replaceChildren(...residents().map((resident) => {
        const count = counts[resident.id] || 0;
        const row = element("li", undefined, "count-row");
        row.append(element("span", resident.full_name), element("strong", count + (count === 1 ? " fall" : " falls"), count ? "count-badge has-falls" : "count-badge"));
        return row;
      }));
    } catch (error) {
      if (request === generation) status("care-status", error.message, true);
    }
  }

  async function refreshContacts() {
    const id = workspaceId();
    const list = $("care-contacts");
    if (!id) {
      list.replaceChildren();
      return;
    }
    try {
      const contacts = await api("/care/locations/" + id + "/contacts");
      if (id !== workspaceId()) return;
      list.replaceChildren(...contacts.map((contact) => {
        const row = element("li", undefined, "contact-row");
        const label = element("div", undefined, "contact-main");
        const initials = contact.name.replace(/^(Dr\.|Nurse)\s+/i, "").trim().split(/\s+/).slice(0, 2).map(part => part[0]).join("").toUpperCase();
        const badge = element("span", initials, "contact-avatar role-" + contact.role);
        const text = element("div", undefined, "contact-text");
        const resident = contact.person_id ? state.profiles.find((profile) => profile.id === contact.person_id)?.full_name : "";
        const roles = {nurse: "Nurse", doctor: "Doctor", caregiver: "Caregiver", other: "Staff", family: "Family"};
        const line = element("div", undefined, "contact-line");
        line.append(element("strong", contact.name), element("span", roles[contact.role] || contact.role, "role-chip role-" + contact.role));
        text.append(line, element("span", contact.phone + (resident ? " · for " + resident : ""), "muted contact-meta"));
        label.append(badge, text);
        if (contact.notify) line.append(element("span", "Gets fall alerts", "badge good alert-optin"));
        const remove = element("button", "Remove", "secondary");
        remove.type = "button";
        remove.addEventListener("click", async () => {
          remove.disabled = true;
          try {
            await api("/care/contacts/" + contact.id, {method: "DELETE"});
            await refreshContacts();
          } catch (error) {
            status("contact-status", error.message, true);
            remove.disabled = false;
          }
        });
        row.append(label, remove);
        return row;
      }));
    } catch (error) {
      status("contact-status", error.message, true);
    }
  }

  location.addEventListener("change", () => {
    previousEvents = "";
    fillSelect($("contact-resident"), residents(), "full_name", "Choose a resident");
    fillSelect($("enrollment-resident"), residents(), "full_name", "Choose a resident");
    refreshAlerts();
    refreshContacts();
  });
  $("contact-role").addEventListener("change", () => {
    const family = $("contact-role").value === "family";
    const canNotify = family || $("contact-role").value === "nurse";
    $("notify-label").hidden = !canNotify;
    if (!canNotify) $("contact-form").elements.notify.checked = false;
    $("family-resident").hidden = !family;
    $("contact-resident").required = family;
  });
  submit("contact-form", "contact-status", async (data, form) => {
    const id = workspaceId();
    if (!id) throw new Error("Your workspace could not be identified. Use Change care setting to enter your registered location again.");
    await post("/care/contacts", {role: data.role, name: data.name.trim(), phone: data.phone.trim(),
      notify: data.notify === "on", location_id: Number(id),
      person_id: data.role === "family" ? Number(data.person_id) : null});
    form.reset();
    $("contact-role").dispatchEvent(new Event("change"));
    status("contact-status", "Contact saved.");
    await refreshContacts();
    $("contact-add").open = false;
  });
  submit("enrollment-form", "enrollment-status", async (_, form) => {
    const id = $("enrollment-resident").value;
    if (!id) throw new Error("Choose a resident first.");
    const result = await api("/care/profiles/" + id + "/faces", {method: "PUT", body: new FormData(form)});
    form.reset();
    $("enrollment-resident").value = id;
    status("enrollment-status", result.enrolled + " references saved. Restart the camera monitor to reload them.");
  });
  $("remove-references").addEventListener("click", async () => {
    const id = $("enrollment-resident").value;
    if (!id) {
      status("enrollment-status", "Choose a resident first.", true);
      return;
    }
    try {
      await api("/care/profiles/" + id + "/faces", {method: "DELETE"});
      status("enrollment-status", "References removed. Restart the camera monitor to reload the references.");
    } catch (error) {
      status("enrollment-status", error.message, true);
    }
  });
  setInterval(() => {
    if (!$("care").hidden) refreshAlerts();
  }, 2000);
  return () => {
    fillSelect(location, state.locations, "name", "Choose a care location");
    location.value = sessionStorage.getItem("workspace-location") || "";
    fillSelect($("contact-resident"), residents(), "full_name", "Choose a resident");
    fillSelect($("enrollment-resident"), residents(), "full_name", "Choose a resident");
    previousEvents = "";
    refreshContacts();
    if (!$("care").hidden) refreshAlerts();
  };
}
