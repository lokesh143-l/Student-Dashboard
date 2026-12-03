document.addEventListener("DOMContentLoaded", () => {
  const menuToggle = document.querySelector(".menu-toggle");
  const navigation = document.querySelector(".main-nav");
  menuToggle?.addEventListener("click", () => {
    const expanded = menuToggle.getAttribute("aria-expanded") === "true";
    menuToggle.setAttribute("aria-expanded", String(!expanded));
    navigation?.classList.toggle("nav-open", !expanded);
  });

  if (typeof Chart === "undefined") return;
  Chart.defaults.font.family = "'DM Sans', sans-serif";
  Chart.defaults.color = "#788197";
  Chart.defaults.borderColor = "#edf0f5";
  const palette = ["#5774ef", "#a9b5fb", "#f0b879"];
  const create = (element, config) => {
    const canvas = document.getElementById(element);
    if (canvas) new Chart(canvas, config);
  };
  const commonOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: { legend: { display: false } },
  };
  const dashboard = window.dashboardData;
  if (dashboard) {
    create("readinessChart", {
      type: "doughnut",
      data: {
        labels: Object.keys(dashboard.readiness),
        datasets: [{
          data: Object.values(dashboard.readiness),
          backgroundColor: palette,
          borderWidth: 0,
          hoverOffset: 5,
        }],
      },
      options: {
        ...commonOptions,
        cutout: "72%",
        plugins: {
          legend: {
            display: true,
            position: "bottom",
            labels: { usePointStyle: true, pointStyle: "circle", padding: 18, boxWidth: 8 },
          },
        },
      },
    });
    create("skillsChart", {
      type: "radar",
      data: {
        labels: ["Programming", "Aptitude", "Communication", "Technical", "Interview"],
        datasets: [{
          label: "Cohort average",
          data: dashboard.skills,
          borderColor: "#5774ef",
          backgroundColor: "rgba(87, 116, 239, .13)",
          pointBackgroundColor: "#5774ef",
          pointRadius: 3,
          borderWidth: 2,
        }],
      },
      options: {
        ...commonOptions,
        scales: {
          r: {
            min: 0,
            max: 100,
            ticks: { stepSize: 25, backdropColor: "transparent", font: { size: 9 } },
            grid: { color: "#edf0f5" },
            angleLines: { color: "#edf0f5" },
            pointLabels: { font: { size: 10 } },
          },
        },
      },
    });
    const createBars = (id, labels, values, color) => create(id, {
      type: "bar",
      data: {
        labels,
        datasets: [{ data: values, backgroundColor: color, borderRadius: 6, maxBarThickness: 36 }],
      },
      options: {
        ...commonOptions,
        scales: {
          y: { beginAtZero: true, grid: { drawTicks: false }, border: { display: false } },
          x: { grid: { display: false }, border: { display: false } },
        },
      },
    });
    createBars("cgpaChart", dashboard.cgpa.labels, dashboard.cgpa.values, "#8c9cf5");
    createBars("programmingChart", dashboard.programming.labels, dashboard.programming.values, "#7cc7b1");
  }

  const analytics = window.analyticsData;
  if (analytics) {
    create("correlationChart", {
      type: "bar",
      data: {
        labels: analytics.labels,
        datasets: [{
          data: analytics.correlations,
          backgroundColor: analytics.correlations.map((value) =>
            value >= 0 ? "rgba(87, 116, 239, .78)" : "rgba(240, 152, 125, .82)"
          ),
          borderRadius: 5,
          maxBarThickness: 42,
        }],
      },
      options: {
        ...commonOptions,
        scales: {
          y: {
            min: -1,
            max: 1,
            grid: { drawTicks: false },
            border: { display: false },
          },
          x: {
            grid: { display: false },
            border: { display: false },
            ticks: { maxRotation: 35, minRotation: 25 },
          },
        },
      },
    });
  }
});
