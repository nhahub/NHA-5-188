const $ = id => document.getElementById(id);
let signup = false;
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
    const response = await fetch(signup ? "/auth/signup" : "/auth/signin", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "Check your details and try again.");
    location.replace("./#overview");
  } catch (error) {
    $("auth-status").textContent = error.message;
    $("auth-status").classList.add("error");
  } finally { $("auth-submit").disabled = false; $("auth-toggle").disabled = false; }
};
