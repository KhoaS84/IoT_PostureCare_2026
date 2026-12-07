(function (global) {
  const LABELS_25 = {
    0: "Mũi",
    7: "Tai trái",
    8: "Tai phải",
    11: "Vai trái",
    12: "Vai phải",
    13: "Khuỷu trái",
    14: "Khuỷu phải",
    15: "Cổ tay trái",
    16: "Cổ tay phải",
    23: "Hông trái",
    24: "Hông phải"
  };
  const DRAW_IDS_25 = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24];
  const LABELS_7 = ["Mũi", "Tai trái", "Tai phải", "Vai trái", "Vai phải", "Hông trái", "Hông phải"];

  class Skeleton3DViewer {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.yaw = 0.55;
      this.pitch = 0.22;
      this.dragging = false;
      this.lastX = 0;
      this.lastY = 0;
      this.keypoints = null;
      this.state = "OFF";
      this.subtitle = "Chọn mốc trên trục 24 giờ";

      this._bindEvents();
      this.resize();
      this.render();
    }

    _bindEvents() {
      const start = (x, y) => { this.dragging = true; this.lastX = x; this.lastY = y; };
      const move = (x, y) => {
        if (!this.dragging) return;
        this.yaw += (x - this.lastX) * 0.012;
        this.pitch = Math.max(-0.9, Math.min(0.9, this.pitch + (y - this.lastY) * 0.01));
        this.lastX = x;
        this.lastY = y;
        this.render();
      };
      const end = () => { this.dragging = false; };

      this.canvas.addEventListener("mousedown", (e) => start(e.clientX, e.clientY));
      window.addEventListener("mousemove", (e) => move(e.clientX, e.clientY));
      window.addEventListener("mouseup", end);

      this.canvas.addEventListener("touchstart", (e) => {
        if (e.touches.length === 1) start(e.touches[0].clientX, e.touches[0].clientY);
      }, { passive: true });
      this.canvas.addEventListener("touchmove", (e) => {
        if (e.touches.length === 1) move(e.touches[0].clientX, e.touches[0].clientY);
      }, { passive: true });
      window.addEventListener("touchend", end);
      window.addEventListener("resize", () => { this.resize(); this.render(); });

      if (typeof ResizeObserver === "function" && this.canvas.parentElement) {
        this._ro = new ResizeObserver(() => { this.resize(); this.render(); });
        this._ro.observe(this.canvas.parentElement);
      }
    }

    resize() {
      const rect = this.canvas.parentElement.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      this.w = Math.max(240, rect.width);
      this.h = Math.max(180, rect.height);
      this.canvas.width = Math.round(this.w * dpr);
      this.canvas.height = Math.round(this.h * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    setView(yawDeg, pitchDeg = 12) {
      this.yaw = (yawDeg * Math.PI) / 180;
      this.pitch = (pitchDeg * Math.PI) / 180;
      this.render();
    }

    setData(keypoints, state, subtitle) {
      this.keypoints = Array.isArray(keypoints) && (keypoints.length === 25 || keypoints.length === 7)
        ? keypoints
        : null;
      this.state = state || "OFF";
      this.subtitle = subtitle || "";
      this.render();
    }

    _project(p) {
      const x0 = p[0];
      const y0 = -p[1];
      const z0 = -p[2];

      const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
      const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);

      const x1 = x0 * cy - z0 * sy;
      const z1 = x0 * sy + z0 * cy;
      const y2 = y0 * cp - z1 * sp;
      const z2 = y0 * sp + z1 * cp;

      const fov = 2.4;
      const dist = 1.9;
      const scale = Math.min(this.w, this.h) * 0.72 * (fov / (dist + z2 + 0.5));
      return {
        sx: this.w * 0.5 + x1 * scale,
        sy: this.h * 0.74 - y2 * scale,
        depth: z2
      };
    }

    _drawGrid(ctx) {
      ctx.strokeStyle = "#e2e8f0";
      ctx.lineWidth = 1;
      const step = 0.2;
      for (let i = -2; i <= 2; i++) {
        const a = this._project([i * step, 0.02, -0.4]);
        const b = this._project([i * step, 0.02, 0.4]);
        ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();

        const c = this._project([-0.4, 0.02, i * step]);
        const d = this._project([0.4, 0.02, i * step]);
        ctx.beginPath(); ctx.moveTo(c.sx, c.sy); ctx.lineTo(d.sx, d.sy); ctx.stroke();
      }
      const g0 = this._project([0, 0, 0]);
      const g1 = this._project([0, -0.68, 0]);
      ctx.save();
      ctx.setLineDash([5, 5]);
      ctx.strokeStyle = "#94a3b8";
      ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(g0.sx, g0.sy); ctx.lineTo(g1.sx, g1.sy); ctx.stroke();
      ctx.restore();
    }

    render() {
      const ctx = this.ctx;
      ctx.clearRect(0, 0, this.w, this.h);
      this._drawGrid(ctx);

      if (!this.keypoints) {
        ctx.fillStyle = "#64748b";
        ctx.font = "600 13px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(this.subtitle || "Chưa có dữ liệu 3D", this.w / 2, this.h / 2 - 4);
        return;
      }

      const is25 = this.keypoints.length === 25;
      const idxL = is25 ? 23 : 5;
      const idxR = is25 ? 24 : 6;
      const idxShL = is25 ? 11 : 3;
      const idxShR = is25 ? 12 : 4;
      const idxEarL = is25 ? 7 : 1;
      const idxEarR = is25 ? 8 : 2;

      const hipMid = [
        0.5 * (this.keypoints[idxL][0] + this.keypoints[idxR][0]),
        0.5 * (this.keypoints[idxL][1] + this.keypoints[idxR][1]),
        0.5 * (this.keypoints[idxL][2] + this.keypoints[idxR][2])
      ];
      const pts = this.keypoints.map((k) => [k[0] - hipMid[0], k[1] - hipMid[1], k[2] - hipMid[2]]);
      const shMid = [0.5 * (pts[idxShL][0] + pts[idxShR][0]), 0.5 * (pts[idxShL][1] + pts[idxShR][1]), 0.5 * (pts[idxShL][2] + pts[idxShR][2])];
      const earMid = [0.5 * (pts[idxEarL][0] + pts[idxEarR][0]), 0.5 * (pts[idxEarL][1] + pts[idxEarR][1]), 0.5 * (pts[idxEarL][2] + pts[idxEarR][2])];

      const proj = pts.map((p) => this._project(p));
      const pHip = this._project([0, 0, 0]);
      const pSh = this._project(shMid);
      const pEar = this._project(earMid);

      const stateColor =
        this.state === "GOOD" ? "#16a34a" :
        this.state === "ALARM" ? "#dc2626" :
        this.state === "WARNING" ? "#d97706" : "#64748b";
      const armColor = "#0284c7";

      const line = (a, b, col, lw) => {
        ctx.strokeStyle = col;
        ctx.lineWidth = lw;
        ctx.lineCap = "round";
        ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
      };

      line(proj[idxShL], proj[idxShR], stateColor, 4);
      line(proj[idxL], proj[idxR], stateColor, 3.5);
      line(proj[idxShL], proj[idxL], stateColor, 3);
      line(proj[idxShR], proj[idxR], stateColor, 3);

      line(pHip, pSh, "#2563eb", 4.2);
      line(pSh, pEar, "#2563eb", 4.2);

      line(proj[0], proj[idxEarL], stateColor, 2.5);
      line(proj[0], proj[idxEarR], stateColor, 2.5);
      line(proj[idxEarL], proj[idxEarR], "#94a3b8", 2);

      if (is25) {
        line(proj[11], proj[13], armColor, 3.2);
        line(proj[13], proj[15], armColor, 2.8);
        line(proj[12], proj[14], armColor, 3.2);
        line(proj[14], proj[16], armColor, 2.8);
        for (const [a, b] of [[15, 17], [15, 19], [15, 21], [16, 18], [16, 20], [16, 22]]) {
          line(proj[a], proj[b], "#7dd3fc", 1.5);
        }
      }

      const drawList = is25 ? DRAW_IDS_25 : [0, 1, 2, 3, 4, 5, 6];
      const order = drawList
        .map((idx) => ({ p: proj[idx], idx }))
        .sort((a, b) => b.p.depth - a.p.depth);

      for (const { p, idx } of order) {
        const isArm = is25 && (idx === 13 || idx === 14 || idx === 15 || idx === 16);
        const isHead = idx === 0 || idx === idxEarL || idx === idxEarR;
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, idx === 0 ? 6 : isArm ? 4.5 : 5.2, 0, Math.PI * 2);
        ctx.fillStyle = "#ffffff";
        ctx.fill();
        ctx.lineWidth = 2.2;
        ctx.strokeStyle = isArm ? armColor : isHead ? "#2563eb" : stateColor;
        ctx.stroke();

        const lbl = is25 ? LABELS_25[idx] : LABELS_7[idx];
        if (lbl) {
          ctx.fillStyle = "#334155";
          ctx.font = "600 10px sans-serif";
          ctx.textAlign = "left";
          ctx.fillText(lbl, p.sx + 7, p.sy + 3);
        }
      }

      if (this.subtitle) {
        ctx.fillStyle = "#475569";
        ctx.font = "600 12px sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(this.subtitle, 14, 22);
      }
    }
  }

  global.Skeleton3DViewer = Skeleton3DViewer;
})(window);
