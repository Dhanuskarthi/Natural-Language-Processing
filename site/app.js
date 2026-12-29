(function () {
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // 1. Subtle hero particles (disabled if reduced-motion)
  const canvas = document.getElementById("hero-particles");
  if (canvas && !reducedMotion) {
    const ctx = canvas.getContext("2d");
    let width = (canvas.width = canvas.offsetWidth);
    let height = (canvas.height = canvas.offsetHeight);
    const dots = Array.from({ length: 28 }, () => ({
      x: Math.random() * width,
      y: Math.random() * height,
      r: Math.random() * 2 + 1,
      vx: (Math.random() - 0.5) * 0.35,
      vy: (Math.random() - 0.5) * 0.35,
    }));

    window.addEventListener("resize", () => {
      width = canvas.width = canvas.offsetWidth;
      height = canvas.height = canvas.offsetHeight;
    });

    function draw() {
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = "rgba(45, 212, 191, 0.35)";
      for (const d of dots) {
        d.x = (d.x + d.vx + width) % width;
        d.y = (d.y + d.vy + height) % height;
        ctx.beginPath();
        ctx.arc(d.x, d.y, d.r, 0, Math.PI * 2);
        ctx.fill();
      }
      requestAnimationFrame(draw);
    }
    draw();
  }

  // 2. Scroll reveal via IntersectionObserver
  const revealEls = document.querySelectorAll(".reveal");
  if ("IntersectionObserver" in window && !reducedMotion) {
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            io.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.12 }
    );
    revealEls.forEach((el) => io.observe(el));
  } else {
    revealEls.forEach((el) => el.classList.add("is-visible"));
  }

  // 3. Interactive 32-bit vs 8-bit explainer slider
  const slider = document.getElementById("bit-slider");
  const bitLabel = document.getElementById("bit-label");
  const weightPreview = document.getElementById("weight-preview");
  const weightBytes = document.getElementById("weight-bytes");
  const boxPct = document.getElementById("box-pct");
  const boxFill = document.getElementById("model-box-fill");

  function updateBitExplainer(bits) {
    const b = Number(bits);
    const bytes = b / 8;
    const pct = Math.round((b / 32) * 100);
    if (b === 8) {
      bitLabel.textContent = "8-bit (INT8)";
      weightPreview.textContent = "24";
    } else if (b === 16) {
      bitLabel.textContent = "16-bit (FP16)";
      weightPreview.textContent = "0.1875";
    } else if (b === 24) {
      bitLabel.textContent = "24-bit";
      weightPreview.textContent = "0.18749";
    } else {
      bitLabel.textContent = "32-bit (FP32)";
      weightPreview.textContent = "0.18749213";
    }
    weightBytes.textContent = `${bytes} byte${bytes === 1 ? "" : "s"} per weight`;
    boxPct.textContent = `${pct}%`;
    boxFill.style.width = `${pct}%`;
  }

  if (slider) {
    slider.addEventListener("input", (e) => updateBitExplainer(e.target.value));
    updateBitExplainer(slider.value);
  }

  // 4. Count-up helper
  function animateNumber(el, target, decimals, suffix) {
    if (reducedMotion) {
      el.textContent = `${target.toFixed(decimals)}${suffix}`;
      return;
    }
    const start = performance.now();
    const duration = 600;
    function tick(now) {
      const p = Math.min(1, (now - start) / duration);
      const val = target * p;
      el.textContent = `${val.toFixed(decimals)}${suffix}`;
      if (p < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  // 5. Load registry.json and render KPIs, table, and Chart.js bar chart
  let chartInstance = null;
  let onnxModels = [];

  function renderChart(metric) {
    const canvasEl = document.getElementById("results-chart");
    if (!canvasEl || typeof Chart === "undefined" || !onnxModels.length) return;

    const families = [...new Set(onnxModels.map((m) => m.family))];
    const getVal = (fam, prec) => {
      const found = onnxModels.find((m) => m.family === fam && m.precision === prec);
      if (!found) return 0;
      if (metric === "accuracy") return Number((found.accuracy * 100).toFixed(2));
      if (metric === "size_mb") return Number(found.size_mb.toFixed(2));
      return Number(found.latency_ms.bs1.p50.toFixed(2));
    };

    const metricLabel =
      metric === "accuracy"
        ? "Accuracy (%)"
        : metric === "size_mb"
        ? "Disk Size (MB)"
        : "Time per question p50 (ms)";

    if (chartInstance) chartInstance.destroy();
    chartInstance = new Chart(canvasEl.getContext("2d"), {
      type: "bar",
      data: {
        labels: families,
        datasets: [
          {
            label: "32-bit (FP32)",
            data: families.map((f) => getVal(f, "FP32")),
            backgroundColor: "#64748B",
            borderRadius: 6,
          },
          {
            label: "8-bit (INT8)",
            data: families.map((f) => getVal(f, "INT8")),
            backgroundColor: "#2DD4BF",
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        animation: { duration: reducedMotion ? 0 : 600 },
        plugins: {
          legend: { labels: { color: "#F8FAFC" } },
          title: { display: true, text: metricLabel, color: "#F8FAFC" },
        },
        scales: {
          x: { ticks: { color: "#CBD5E1" }, grid: { color: "rgba(51,65,85,0.4)" } },
          y: { ticks: { color: "#CBD5E1" }, grid: { color: "rgba(51,65,85,0.4)" } },
        },
      },
    });
  }

  fetch("data/registry.json")
    .then((res) => res.json())
    .then((registry) => {
      onnxModels = registry
        .filter((m) => m.name.includes("onnx"))
        .sort((a, b) => a.family.localeCompare(b.family) || (a.precision === "FP32" ? -1 : 1));

      if (!onnxModels.length) return;

      const bestAcc = Math.max(...onnxModels.map((m) => m.accuracy * 100));
      const smallest = Math.min(...onnxModels.map((m) => m.size_mb));
      const fastest = Math.min(...onnxModels.map((m) => m.latency_ms.bs1.p50));

      animateNumber(document.querySelector('[data-kpi="best-acc"]'), bestAcc, 2, "%");
      animateNumber(document.querySelector('[data-kpi="smallest-size"]'), smallest, 2, " MB");
      animateNumber(document.querySelector('[data-kpi="fastest-p50"]'), fastest, 2, " ms");

      const tbody = document.getElementById("results-tbody");
      tbody.innerHTML = onnxModels
        .map((m) => {
          const prec = m.precision === "INT8" ? "8-bit (INT8)" : "32-bit (FP32)";
          return `<tr>
            <td>${m.family}</td>
            <td>${prec}</td>
            <td>${(m.accuracy * 100).toFixed(2)}%</td>
            <td>${m.size_mb.toFixed(2)}</td>
            <td>${m.latency_ms.bs1.p50.toFixed(2)}</td>
            <td>${m.latency_ms.bs1.p95.toFixed(2)}</td>
          </tr>`;
        })
        .join("");

      renderChart("accuracy");
    })
    .catch(() => {
      const tbody = document.getElementById("results-tbody");
      if (tbody) tbody.innerHTML = '<tr><td colspan="6">Could not load site/data/registry.json.</td></tr>';
    });

  document.querySelectorAll(".chart-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".chart-tab").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      renderChart(btn.dataset.metric);
    });
  });
})();
