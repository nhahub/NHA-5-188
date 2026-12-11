const params = new URLSearchParams(location.search);
const residentId = Number(params.get("resident"));
if (params.get("embedded") === "1") document.body.classList.add("embedded-resident");
const el = id => document.getElementById(id);
const today = () => new Date().toISOString().slice(0,10);
el("day").value = today();
let revision, selected, data, generation = 0, residentDetails, careLocation;
const notified = new Set();
const openCards = new Set();
const profileLabels = {conditions:"Conditions and chronic illnesses (one per line)", injuries:"Current and previous injuries (one per line)", allergies:"Allergies (one per line)", history:"Medical history",notes:"Medical notes",doctor:"Doctor information",emergency:"Medical emergency contact"};
const rxLabels = {name:"Medication name",dosage:"Dosage",instructions:"Instructions",frequency:"Frequency",times:"Administration times",start:"Start date",end:"End date (optional)",prescriber:"Prescribing doctor (optional)",notes:"Additional notes (optional)"};
// Medication times are stored in UTC; people read and enter them in their local time.
const localHM = hm => { const d = new Date(); d.setUTCHours(Number(hm.slice(0, 2)), Number(hm.slice(3, 5)), 0, 0); return d.toTimeString().slice(0, 5); };
const utcHM = hm => { const d = new Date(); d.setHours(Number(hm.slice(0, 2)), Number(hm.slice(3, 5)), 0, 0); return d.toISOString().slice(11, 16); };
const localStamp = value => { const d = new Date(/(?:Z|[+-]\d\d:\d\d)$/.test(value) ? value : value + "Z"); return Number.isNaN(d.getTime()) ? value : d.toLocaleString("en-GB", {day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit", hour12: false}); };
function form(id,labels,button){
  for(const [name,title] of Object.entries(labels)){
    if (name === "times") {
      const group = document.createElement("fieldset");
      group.className = "time-picker-group";
      const legend = document.createElement("legend");
      legend.textContent = title;
      const hint = document.createElement("p");
      hint.className = "muted";
      hint.textContent = "Times are in your local time.";
      const rows = document.createElement("div");
      rows.className = "time-picker-rows";
      const add = document.createElement("button");
      add.type = "button";
      add.className = "secondary";
      add.textContent = "Add another time";
      function addTime() {
        const row = document.createElement("div");
        row.className = "time-picker-row";
        const label = document.createElement("label");
        label.textContent = "Time " + (rows.children.length + 1);
        const input = document.createElement("input");
        input.type = "time";
        input.name = "times";
        input.required = true;
        label.append(input);
        row.append(label);
        if (rows.children.length) {
          const remove = document.createElement("button");
          remove.type = "button";
          remove.className = "secondary";
          remove.textContent = "Remove";
          remove.onclick = () => { row.remove(); [...rows.children].forEach((item, index) => { item.querySelector("label").firstChild.textContent = "Time " + (index + 1); }); add.disabled = false; };
          row.append(remove);
        }
        rows.append(row);
        add.disabled = rows.children.length >= 24;
      }
      add.onclick = addTime;
      addTime();
      el(id).addEventListener("reset", () => { while (rows.children.length > 1) rows.lastElementChild.remove(); add.disabled = false; });
      group.append(legend, hint, rows, add);
      el(id).append(group);
      continue;
    }
    const label=document.createElement("label"), input=document.createElement(name==="frequency"?"select":id==="profileForm"?"textarea":"input");
    if(name==="frequency")input.append(new Option("Daily"),new Option("Weekly (start weekday)","Weekly"));
    label.textContent=title; input.name=name;
    if(["start","end"].includes(name)) input.type="date";
    input.required=id==="rx" && !["end","prescriber","notes"].includes(name);
    label.append(input); el(id).append(label);
  }
  const submit=document.createElement("button"); submit.textContent=button; el(id).append(submit);
}
form("profileForm",profileLabels,"Save profile");
form("rx",rxLabels,"Add medication");
async function api(path,method="GET",body){
  const response=await fetch("/medical/"+path+(path.includes("?")?"&":"?")+"location="+el("location").value,{method,cache:"no-store",headers:{"X-Care-Contact":el("caregiver").value,"Content-Type":"application/json"},body:body && JSON.stringify(body)});
  if(!response.ok){const e=await response.json();throw Error(typeof e.detail==="string"?e.detail:"Check the entered values.");}
  return response.json();
}
function list(id,items,format){
  const box=el(id); box.replaceChildren();
  if(!items.length) box.textContent="No entries.";
  for(const item of items){const p=document.createElement("p"); p.textContent=format(item);box.append(p);}
}
function render(edit=false){
  const r=data.residents.find(x=>String(x.id)===el("resident").value);
  if(!r){el("message").textContent="No residents assigned.";el("content").hidden=true;return;}
  selected=r.id; el("resident-name").textContent=r.full_name;
  el("insight-medications").textContent=r.medications.length;
  el("insight-due").textContent=data.doses.filter(d=>d.resident===residentId && d.status==="Due").length;
  if(edit){
    revision=r.revision;
    for(const k of Object.keys(profileLabels)) el("profileForm").elements[k].value=Array.isArray(r[k])?r[k].join("\n"):r[k];
    el("rx").reset();
  }
  el("contact").textContent=[r.emergency_contact_name,r.emergency_contact_phone].filter(Boolean).join(" · ");
  const values=el("profile-values"); values.replaceChildren();
  for (const [key,label] of Object.entries(profileLabels)) {
    const row=document.createElement("div"); row.className="profile-value";
    const title=document.createElement("strong"); title.textContent=label.replace(" (one per line)", "");
    const value=document.createElement("p"); value.textContent=(Array.isArray(r[key]) ? r[key].join(", ") : r[key]) || "Not provided";
    row.append(title,value); values.append(row);
  }
  const active=el("active"); active.replaceChildren();
  if (!r.medications.length) active.textContent="No medications added yet.";
  for (const med of r.medications) {
    const card=document.createElement("details"); card.className="medicine-card";
    const key="med-"+med.id; card.open=openCards.has(key);
    card.ontoggle=()=>card.open ? openCards.add(key) : openCards.delete(key);
    const summary=document.createElement("summary");
    const name=document.createElement("strong"); name.textContent=med.name;
    const subtitle=document.createElement("span"); subtitle.className="muted"; subtitle.textContent=[med.dosage,med.frequency,med.times.map(localHM).join(", ")].filter(Boolean).join(" · ");
    summary.append(name,subtitle);
    const info=document.createElement("div"); info.className="medicine-details";
    for (const [label,value] of [["Times",med.times.map(localHM).join(", ")],["Starts",med.start],["Ends",med.end],["Instructions",med.instructions],["Prescriber",med.prescriber],["Notes",med.notes]]) {
      if (!value) continue;
      const line=document.createElement("p"), title=document.createElement("strong"); title.textContent=label+": "; line.append(title,document.createTextNode(value)); info.append(line);
    }
    card.append(summary,info); active.append(card);
  }
  list("updates",r.updates,u=>[localStamp(u.at),u.actor,u.action].join(" · "));
  const due=data.doses.filter(d=>d.resident===residentId && d.status==="Due");
  const displayTime=value => {
    if (!value) return "";
    const at=new Date(value + "Z");
    if (Number.isNaN(at.getTime())) return value.replace("T", " ");
    return at.toLocaleDateString("en-GB", {day: "numeric", month: "short"}) + ", " + at.toTimeString().slice(0, 5);
  };
  function timing(dose) {
    if (!dose.recorded || dose.status !== "Given") return "";
    const seconds = Math.round((Date.parse(dose.recorded + "Z") - Date.parse(dose.at + "Z")) / 1000);
    if (!Number.isFinite(seconds)) return "";
    if (seconds === 0) return "Recorded at the scheduled time";
    const amount = Math.abs(seconds);
    const parts = [];
    if (amount >= 3600) parts.push(Math.floor(amount / 3600) + " hr");
    if (Math.floor(amount / 60) % 60) parts.push((Math.floor(amount / 60) % 60) + " min");
    if (amount % 60) parts.push((amount % 60) + " sec");
    return parts.join(" ") + (seconds > 0 ? " after scheduled time" : " before scheduled time");
  }
  function detailLine(label, value) {
    const line=document.createElement("p"), title=document.createElement("strong");
    title.textContent=label+": "; line.append(title,document.createTextNode(value)); return line;
  }
  function renderDoses(id, doses) {
    const box=el(id); box.replaceChildren();
    if (!doses.length) { const note=document.createElement("p"); note.className=id === "alerts" ? "empty-note all-clear" : "empty-note"; note.textContent = id === "alerts" ? "All caught up. No doses due right now." : "No doses for this selection."; box.append(note); return; }
    for (const dose of doses) {
      const row=document.createElement("details"); row.className="dose-row";
      const key=id+"-"+dose.id; row.open=openCards.has(key);
      row.ontoggle=()=>row.open ? openCards.add(key) : openCards.delete(key);
      const summary=document.createElement("summary");
      const title=document.createElement("strong"); title.textContent=dose.name + (dose.dosage ? " · " + dose.dosage : "");
      const badge=document.createElement("span"); badge.className="dose-badge " + dose.status.toLowerCase(); badge.textContent=dose.status;
      const scheduled=document.createElement("span"); scheduled.className="dose-summary-time"; scheduled.textContent=displayTime(dose.at);
      summary.append(title,badge,scheduled); row.append(summary);
      const info=document.createElement("div"); info.className="dose-details";
      info.append(detailLine("Scheduled",displayTime(dose.at)));
      if (dose.recorded) {
        info.append(detailLine(dose.status === "Given" ? "Recorded as given" : "Recorded",displayTime(dose.recorded)));
        const difference=timing(dose); if (difference) { const note=document.createElement("p"); note.className="timing-note"; note.textContent=difference; info.append(note); }
        if (dose.actor) info.append(detailLine("Recorded by",dose.actor.replace(/\s*\(contact \d+\)$/, "")));
      }
      if (dose.instructions) info.append(detailLine("Instructions",dose.instructions));
      row.append(info);
      if (dose.status === "Due") {
        const actions=document.createElement("div"); actions.className="dose-actions";
        for (const decision of ["Given", "Skipped", "Missed"]) {
          const button=document.createElement("button"); button.type="button";
          button.textContent="Mark " + decision;
          if (decision !== "Given") button.className="secondary";
          button.onclick=async()=>{
            const message=el(id === "timeline" ? "dose-status" : "message");
            if (!el("caregiver").value) { message.textContent="Select a recording caregiver at the top of the page first."; return; }
            if (!confirm("Record " + decision.toLowerCase() + " for " + dose.name + "?")) return;
            button.disabled=true;
            try {
              await api(dose.resident+"/doses/"+dose.id,"POST",{status:decision});
              message.textContent="Dose marked " + decision.toLowerCase() + ".";
              await refresh();
            } catch(error) { message.textContent=error.message; button.disabled=false; }
          };
          actions.append(button);
        }
        info.append(actions);
      }
      box.append(row);
    }
  }
  renderDoses("alerts",due);
  for (const d of due) {
    if(window.Notification?.permission==="granted"&&!notified.has(d.id)){
      new Notification("Medication due",{body:"Open the RAFIQ medical workspace.",tag:"medication-"+d.id});notified.add(d.id);
    }
  }
  const filtered=data.doses.filter(d=>d.resident===selected && d.at.startsWith(el("day").value) && (el("status").value==="All"||d.status===el("status").value));
  renderDoses("timeline",filtered);
  renderDoses("records",data.doses.filter(d=>d.resident===selected && d.at.startsWith(el("day").value) && d.recorded));
}
async function refresh(edit=false){
  const n=++generation, result=await api("overview?day="+el("day").value+"&resident_id="+residentId);
  if(n!==generation)return;
  data=result;const old=el("resident").value;
  el("resident").replaceChildren(...data.residents.filter(r=>r.id===residentId).map(r=>new Option(r.full_name,r.id)));
  if(data.residents.some(r=>String(r.id)===old))el("resident").value=old;
  el("content").hidden=false;render(edit||selected!==Number(el("resident").value));
}
async function act(fn){try{await fn();}catch(e){el("message").textContent=e.message;}}
async function chooseLocation(){
  ++generation;
  selected=null;
  el("content").hidden=true;
  el("caregiver").replaceChildren(new Option("Select responsible contact",""));
  const location=el("location").value;
  const response=await fetch("/care/locations/"+location+"/contacts");
  if(!response.ok)throw Error("Unable to load caregivers.");
  const contacts=await response.json();
  if(location!==el("location").value)return;
  for(const c of contacts.filter(c=>["nurse","doctor","caregiver","other"].includes(c.role) || (el("location").selectedOptions[0]?.dataset.type==="home" && c.person_id===residentId && c.role==="family")))el("caregiver").append(new Option(c.name,c.id));
  el("message").textContent=contacts.some(c=>["nurse","doctor","caregiver","other"].includes(c.role) || (el("location").selectedOptions[0]?.dataset.type==="home" && c.person_id===residentId && c.role==="family"))?"":"Add an eligible contact under Care records to record medical changes.";
  await refresh(true);
}
el("location").onchange=()=>act(chooseLocation);
act(async()=>{
  const response=await fetch("/locations");if(!response.ok)throw Error("Unable to load locations.");
  const locations=await response.json();
  const loc=locations.find(l=>l.id===Number(params.get("location")) && l.location_type===sessionStorage.getItem("care-setting"));
  if(!loc || !residentId){ if (params.get("embedded") === "1") { el("message").textContent="This resident is unavailable in the current workspace."; return; } location.replace("./#people");return;}
  careLocation=loc;
  const option=new Option(loc.name,loc.id);option.dataset.type=loc.location_type;
  el("location").replaceChildren(option);
  if(locations.length) { await Promise.all([chooseLocation(), loadResidentDetails(), loadFallHistory()]); } else el("message").textContent="Add a care location and resident under People & locations.";
});
async function loadResidentDetails() {
  const response=await fetch("/profiles?location_id="+careLocation.id, {cache:"no-store"});
  if (!response.ok) throw Error("Unable to load resident details.");
  residentDetails=(await response.json()).find(item=>item.id===residentId);
  if (!residentDetails) throw Error("Resident not found at this location.");
  const r=residentDetails;
  el("resident-name").textContent=r.full_name;
  el("resident-meta").textContent=[r.age == null ? "Age not provided" : "Age " + r.age, careLocation.name].join(" · ");
  el("resident-emergency").textContent=[r.emergency_contact_name,r.emergency_contact_phone].filter(Boolean).join(" · ") || "No emergency contact added";
  const hasPhoto=typeof r.face_image_path === "string" && /^data:image\/(png|jpeg|webp);base64,/.test(r.face_image_path);
  el("resident-photo").hidden=!hasPhoto; el("resident-initial").hidden=hasPhoto;
  if (hasPhoto) el("resident-photo").src=r.face_image_path;
  el("resident-initial").textContent=r.full_name.trim().split(/\s+/).slice(0, 2).map(part => part[0]).join("").toUpperCase() || "R";
}
async function loadFallHistory() {
  const response=await fetch("/history/person/"+residentId, {cache:"no-store"});
  if (!response.ok) { el("resident-falls").textContent="Unable to load fall history."; return; }
  const falls=(await response.json()).filter(event=>event.event_type==="fall_detected");
  el("insight-falls").textContent=falls.length;
  const list=el("resident-falls"); list.replaceChildren();
  if (!falls.length) { list.textContent="No recorded falls."; return; }
  for (const event of falls) {
    const row=document.createElement("div"); row.className="profile-value";
    const title=document.createElement("strong"); title.textContent="Fall detected";
    const detail=document.createElement("p");
    const date=new Date(/(?:Z|[+-]\d\d:\d\d)$/.test(event.occurred_at) ? event.occurred_at : event.occurred_at+"Z");
    detail.textContent=(Number.isNaN(date.getTime()) ? event.occurred_at : localStamp(event.occurred_at))+(event.notes ? " · "+event.notes : "");
    row.append(title,detail); list.append(row);
  }
}
el("edit-resident").onclick=()=>{
  if (!residentDetails) return;
  const f=el("resident-edit-form"); f.reset();
  for (const name of ["full_name","age","emergency_contact_name","emergency_contact_phone"]) f.elements[name].value=residentDetails[name] ?? "";
  f.hidden=false; el("edit-resident").hidden=true; el("resident-edit-status").textContent="";
};
el("cancel-resident").onclick=()=>{el("resident-edit-form").hidden=true;el("edit-resident").hidden=false;};
el("resident-edit-form").onsubmit=async event=>{
  event.preventDefault(); const form=event.currentTarget, button=form.querySelector('button[type="submit"], button:not([type])');
  const status=el("resident-edit-status"); status.textContent=""; status.classList.remove("error"); button.disabled=true;
  try {
    const fields=new FormData(form), file=form.elements.photo.files[0];
    let photo=fields.get("remove_photo") ? null : residentDetails.face_image_path;
    if (file && file.size) {
      if (fields.get("remove_photo")) throw Error("Choose either a replacement photo or remove the current photo.");
      if (file.size > 500*1024 || !["image/png","image/jpeg","image/webp"].includes(file.type)) throw Error("Choose a PNG, JPEG or WebP photo under 500 KB.");
      photo=await new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=()=>reject(Error("Could not read the photo."));reader.readAsDataURL(file);});
    }
    const response=await fetch("/profiles/"+residentId,{method:"PUT",headers:{"Content-Type":"application/json"},body:JSON.stringify({location_id:careLocation.id,full_name:String(fields.get("full_name")).trim(),age:fields.get("age") ? Number(fields.get("age")) : null,emergency_contact_name:String(fields.get("emergency_contact_name")).trim() || null,emergency_contact_phone:String(fields.get("emergency_contact_phone")).trim() || null,face_image_path:photo})});
    if (!response.ok) { const body=await response.json().catch(()=>({}));throw Error(typeof body.detail === "string" ? body.detail : "Unable to save resident details. Restart the server if it is running an older version."); }
    await loadResidentDetails(); await refresh();
    form.hidden=true; el("edit-resident").hidden=false; status.textContent="Resident details saved.";
    if (window.parent !== window) window.parent.postMessage({type:"resident-updated"}, location.origin);
  } catch(error) {status.textContent=error.message;status.classList.add("error");}
  finally {button.disabled=false;}
};
el("resident").onchange=()=>render(true);el("status").onchange=()=>render();el("day").onchange=()=>act(()=>refresh());
el("notify").onclick=()=>act(async()=>{el("message").textContent=window.Notification?"Desktop notifications: "+await Notification.requestPermission():"Desktop notifications unavailable.";});
function setProfileEditing(editing) {
  el("profileForm").hidden = !editing;
  el("cancel-profile").hidden = !editing;
  el("edit-profile").hidden = editing;
  el("profile-summary").hidden = editing;
  if (!editing) el("profile-summary").open = false;
}
el("edit-profile").onclick = () => {
  const resident=data.residents.find(item => item.id === selected);
  if (!resident) return;
  revision=resident.revision;
  for (const key of Object.keys(profileLabels)) el("profileForm").elements[key].value=Array.isArray(resident[key]) ? resident[key].join("\n") : resident[key];
  el("profile-save-status").textContent="";
  setProfileEditing(true);
  el("profileForm").querySelector("textarea")?.focus();
};
el("cancel-profile").onclick = () => { setProfileEditing(false); el("profile-save-status").textContent=""; };
for (const id of ["profileForm", "rx"]) {
  const form = el(id);
  const output = el(id === "rx" ? "rx-save-status" : "profile-save-status");
  form.onsubmit = async e => {
    e.preventDefault();
    output.textContent = "";
    output.classList.remove("error");
    if (!el("caregiver").value) {
      output.textContent = "Select a recording caregiver at the top of this page. If none is available, add a staff contact under People & contacts first.";
      output.classList.add("error");
      return;
    }
    const button = form.querySelector('button[type="submit"], button:not([type])');
    button.disabled = true;
    try {
      const formData = new FormData(form);
      const body = Object.fromEntries(formData);
      if (id === "rx") {
        body.times = formData.getAll("times").map(utcHM);
        if (new Set(body.times).size !== body.times.length) throw Error("Choose a different time for each dose.");
        body.end ||= null;
        await api(selected + "/medications", "POST", body);
        form.reset();
      } else {
        for (const k of ["injuries", "allergies", "conditions"]) body[k] = body[k].split("\n");
        body.revision = revision;
        await api(selected + "/profile", "PUT", body);
      }
      output.textContent = id === "rx" ? "Medication saved." : "Medical profile saved.";
      try {
        await refresh(id === "profileForm");
        if (id === "profileForm") setProfileEditing(false);
      }
      catch (error) { output.textContent += " The page could not refresh: " + error.message; }
    } catch (error) {
      output.textContent = error.message || "Could not save. Please try again.";
      output.classList.add("error");
    } finally { button.disabled = false; }
  };
}
setInterval(()=>{if(el("location").value)act(()=>refresh());},15000);
