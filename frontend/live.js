export function setupLive({$, state, status}) {
  let stream, socket, timer, watchdog, running = false, generation = 0;
  const capture = document.createElement("canvas");
  const video = $("live-video"), overlay = $("live-overlay");
  function stop(message = "Camera is off.", error = false) {
    ++generation; running = false; clearTimeout(timer); clearTimeout(watchdog);
    if (socket) { socket.onclose = null; socket.close(); socket = null; }
    stream?.getTracks().forEach(track => track.stop()); stream = null;
    video.srcObject = null;
    overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
    $("live-start").disabled = false; $("live-stop").disabled = true;
    status("live-status", message, error);
  }
  function send() {
    if (!running || socket?.readyState !== WebSocket.OPEN) return;
    const scale = Math.min(1, 640 / video.videoWidth);
    capture.width = Math.round(video.videoWidth * scale); capture.height = Math.round(video.videoHeight * scale);
    if (!capture.width || !capture.height) { stop("No camera frames available.", true); return; }
    capture.getContext("2d").drawImage(video, 0, 0, capture.width, capture.height);
    socket.send(JSON.stringify({timestamp: performance.now() / 1000, image: capture.toDataURL("image/jpeg", 0.75).split(",")[1]}));
    watchdog = setTimeout(() => stop("The detector stopped responding. Restart monitoring.", true), 30000);
  }
  $("live-start").onclick = async () => {
    const profile = state.profiles.find(person => person.id === state.elderId);
    if (!profile || location.hash !== "#elder/" + profile.id + "/live") {
      status("live-status", "Open a profile to start its live camera.", true); return;
    }
    const current = ++generation;
    $("live-start").disabled = true; $("live-stop").disabled = false;
    try {
      status("live-status", "Requesting camera access…");
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("Camera access requires localhost or HTTPS.");
      const incoming = await navigator.mediaDevices.getUserMedia({video: {width: {ideal: 640}, height: {ideal: 480}}, audio: false});
      if (current !== generation) { incoming.getTracks().forEach(track => track.stop()); return; }
      stream = incoming; video.srcObject = stream; await video.play();
      if (current !== generation) return;
      stream.getVideoTracks()[0].onended = () => stop("Camera disconnected.", true);
      running = true;
      status("live-status", "Loading live pose detector…");
      socket = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/profiles/" + profile.id + "/live");
      watchdog = setTimeout(() => stop("Detector startup timed out. Check local pose weights.", true), 120000);
      socket.onmessage = ({data}) => {
        if (current !== generation) return;
        clearTimeout(watchdog);
        const result = JSON.parse(data);
        if (result.error) { stop(result.error, true); return; }
        if (result.ready) { send(); return; }
        overlay.width = result.width; overlay.height = result.height;
        const ctx = overlay.getContext("2d"); ctx.font = "18px sans-serif"; ctx.lineWidth = 3;
        for (const track of result.tracks) {
          ctx.strokeStyle = ctx.fillStyle = result.falls.includes(track.track_id) ? "#f04438" : "#1dba91";
          const [x1, y1, x2, y2] = track.box;
          ctx.strokeRect(x1, y1, x2 - x1, y2 - y1); ctx.fillText("Track " + track.track_id, x1, Math.max(20, y1 - 6));
        }
        status("live-status", (result.slow ? "Slow monitoring — falls may be missed. " : "Monitoring · ") + result.tracks.length + " person(s) tracked · " + result.processing_ms + " ms per frame", result.slow);
        if (result.falls.length) {
          const alert = document.createElement("p"); alert.className = "status error";
          alert.textContent = "Fall detected at " + new Date().toLocaleTimeString() + " for " + profile.full_name + ". Saved to their fall history. Alert queued.";
          $("live-events").prepend(alert);
          while ($("live-events").children.length > 20) $("live-events").lastChild.remove();
        }
        timer = setTimeout(send, 30);
      };
      socket.onclose = () => stop("Live connection closed. Sign in if needed, then restart monitoring.", true);
      socket.onerror = () => stop("Cannot connect to live monitoring.", true);
    } catch (error) { if (current === generation) stop(error.message, true); }
  };
  $("live-stop").onclick = () => stop();
  window.addEventListener("pagehide", () => stop());
  window.addEventListener("session-ended", () => stop());
  window.addEventListener("hashchange", () => stop());
  document.addEventListener("visibilitychange", () => { if (document.hidden && running) stop("Monitoring stopped because the page was hidden. Restart when ready."); });
}
