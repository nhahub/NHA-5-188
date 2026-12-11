const $ = id => document.getElementById(id);
let signup = false;
let selectedRole = "";
fetch("/auth/me", {cache: "no-store"}).then(response => { if (response.ok) location.replace("./#fall-detection"); }).catch(() => {});
document.querySelectorAll("[data-role]").forEach(button => button.onclick = () => {
  selectedRole = button.dataset.role;
  $("account-role").value = selectedRole;
  $("auth-setting").textContent = selectedRole === "nursing_home" ? "Nursing home" : "Home care";
  $("choose-account-type").hidden = true;
  $("auth-panel").hidden = false;
});
$("change-account-type").onclick = () => { $("auth-panel").hidden = true; $("choose-account-type").hidden = false; };
$("auth-toggle").onclick = () => {
  signup = !signup;
  $("signup-fields").hidden = !signup;
  $("account-name").required = signup;
  $("password").autocomplete = signup ? "new-password" : "current-password";
  $("auth-title").textContent = signup ? "Create your care workspace" : "Welcome back";
  $("auth-submit").textContent = signup ? "Sign up" : "Sign in";
  $("auth-toggle").textContent = signup ? "Already have an account? Sign in" : "Create an account";
  $("auth-status").textContent = "";
};
$("auth-form").onsubmit = async event => {
  event.preventDefault();
  $("auth-submit").disabled = true;
  $("auth-toggle").disabled = true;
  $("auth-status").textContent = "Please wait…";
  try {
    const data = Object.fromEntries(new FormData(event.target));
    data.role = selectedRole;
    const response = await fetch(signup ? "/auth/signup" : "/auth/signin", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "Check your details and try again.");
    if (result.role !== selectedRole) {
      await fetch("/auth/signout", {method: "POST"});
      throw new Error("This account belongs to a different care setting. Please choose the correct setting.");
    }
    sessionStorage.setItem("care-setting", selectedRole === "guardian" ? "home" : "nursing_home");
    sessionStorage.removeItem("workspace-location");
    location.replace("./#fall-detection");
  } catch (error) {
    $("auth-status").textContent = error.message;
    $("auth-status").classList.add("error");
  } finally { $("auth-submit").disabled = false; $("auth-toggle").disabled = false; }
};
