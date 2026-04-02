function startScanAnim(){
  const box = document.getElementById("scanLoader");
  if(box) box.style.display = "block";
}

document.addEventListener("DOMContentLoaded", () => {
  const bar = document.getElementById("meterBar");
  if(bar){
    const pct = parseInt(bar.getAttribute("data-pct") || "0", 10);
    setTimeout(() => { bar.style.width = pct + "%"; }, 250);
  }
});
