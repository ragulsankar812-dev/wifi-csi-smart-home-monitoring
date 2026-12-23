import math
import random
import tkinter as tk
from tkinter import ttk
from collections import deque


class SmartHomeSimulation:
    """Illustrative 2D smart-home and synthetic-CSI demonstration."""

    WIDTH = 1200
    HEIGHT = 610

    ACTIVITIES = {
        "empty": {"label": "EMPTY", "color": "#94a3b8", "level": 0.05},
        "entering": {"label": "ENTERING", "color": "#38bdf8", "level": 0.65},
        "walking": {"label": "WALKING", "color": "#a78bfa", "level": 0.90},
        "standing": {"label": "STANDING", "color": "#34d399", "level": 0.18},
        "leaving": {"label": "LEAVING", "color": "#fbbf24", "level": 0.62},
    }

    def __init__(self, root):
        self.root = root
        self.root.title("Smart Home | Wi-Fi Sensing Virtual Simulation")
        self.root.geometry("1220x780")
        self.root.minsize(1120, 720)
        self.root.configure(bg="#0b1220")

        self.activity = "empty"
        self.person_visible = False
        self.person_x = 240.0
        self.person_y = 455.0
        self.route = []
        self.route_loop = False
        self.walk_phase = 0.0
        self.tick = 0
        self.signal_history = deque([0.18] * 90, maxlen=90)
        self.auto_demo = False
        self.demo_index = 0
        self.demo_after_id = None

        self._build_ui()
        self._draw_static_scene()
        self._update_dynamic_scene()
        self.root.bind("1", lambda _event: self.manual_activity("empty"))
        self.root.bind("2", lambda _event: self.manual_activity("entering"))
        self.root.bind("3", lambda _event: self.manual_activity("walking"))
        self.root.bind("4", lambda _event: self.manual_activity("standing"))
        self.root.bind("5", lambda _event: self.manual_activity("leaving"))
        self.root.bind("<space>", lambda _event: self.toggle_demo())
        self.root.bind("r", lambda _event: self.reset_simulation())
        self.root.bind("R", lambda _event: self.reset_simulation())
        self.root.after(60, self._animate)

    def _build_ui(self):
        header = tk.Frame(self.root, bg="#0b1220", height=76)
        header.pack(fill="x", padx=22, pady=(12, 0))
        header.pack_propagate(False)

        title_block = tk.Frame(header, bg="#0b1220")
        title_block.pack(side="left", fill="y")
        tk.Label(
            title_block,
            text="SMART HOME  /  VIRTUAL ENVIRONMENT",
            bg="#0b1220", fg="#f8fafc",
            font=("Segoe UI", 19, "bold")
        ).pack(anchor="w", pady=(5, 0))
        tk.Label(
            title_block,
            text="Privacy-preserving human activity monitoring using Wi-Fi CSI (simulation)",
            bg="#0b1220", fg="#94a3b8",
            font=("Segoe UI", 9)
        ).pack(anchor="w", pady=(2, 0))

        self.header_status = tk.Label(
            header, text="●  SIMULATION MODE",
            bg="#0b1220", fg="#38bdf8",
            font=("Segoe UI", 10, "bold")
        )
        self.header_status.pack(side="right", padx=8, pady=20)

        self.canvas = tk.Canvas(
            self.root,
            width=self.WIDTH,
            height=self.HEIGHT,
            bg="#0f172a",
            highlightthickness=0
        )
        self.canvas.pack(fill="both", expand=True, padx=18, pady=(0, 8))

        controls = tk.Frame(self.root, bg="#0b1220")
        controls.pack(fill="x", padx=20, pady=(0, 12))

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Sim.TButton",
            font=("Segoe UI", 9, "bold"),
            padding=(11, 8),
            background="#1e293b",
            foreground="#e2e8f0",
            borderwidth=0
        )
        style.map(
            "Sim.TButton",
            background=[("active", "#334155"), ("pressed", "#475569")],
            foreground=[("disabled", "#64748b")]
        )

        buttons = [
            ("1  EMPTY", "empty"),
            ("2  ENTERING", "entering"),
            ("3  WALKING", "walking"),
            ("4  STANDING", "standing"),
            ("5  LEAVING", "leaving"),
        ]
        for text, activity in buttons:
            ttk.Button(
                controls,
                text=text,
                style="Sim.TButton",
                command=lambda a=activity: self.manual_activity(a)
            ).pack(side="left", padx=(0, 6))

        ttk.Button(
            controls, text="▶  AUTO DEMO", style="Sim.TButton",
            command=self.toggle_demo
        ).pack(side="left", padx=(10, 6))
        ttk.Button(
            controls, text="↺  RESET", style="Sim.TButton",
            command=self.reset_simulation
        ).pack(side="left", padx=6)

        tk.Label(
            controls,
            text="Keys: 1–5 activities   SPACE: auto demo   R: reset",
            bg="#0b1220", fg="#64748b",
            font=("Segoe UI", 8)
        ).pack(side="right", padx=5)

    def _draw_static_scene(self):
        c = self.canvas
        c.delete("all")

        # Left: room shell and tiled floor.
        x1, y1, x2, y2 = 28, 28, 802, 578
        c.create_rectangle(x1, y1, x2, y2, fill="#d8d2c6", outline="#64748b", width=7)
        c.create_rectangle(x1 + 8, y1 + 8, x2 - 8, y2 - 8,
                           fill="#e8e2d7", outline="#b8b0a2", width=2)
        for x in range(x1 + 30, x2 - 10, 48):
            c.create_line(x, y1 + 10, x, y2 - 10, fill="#d5cfc3", width=1)
        for y in range(y1 + 30, y2 - 10, 48):
            c.create_line(x1 + 10, y, x2 - 10, y, fill="#d5cfc3", width=1)

        # Walls; leave an opening on the left for the entrance door.
        wall = "#334155"
        c.create_line(x1, y1, x2, y1, fill=wall, width=12)
        c.create_line(x2, y1, x2, y2, fill=wall, width=12)
        c.create_line(x1, y2, x2, y2, fill=wall, width=12)
        c.create_line(x1, y1, x1, 405, fill=wall, width=12)
        c.create_line(x1, 492, x1, y2, fill=wall, width=12)
        c.create_text(58, 510, text="MAIN ENTRANCE", fill="#475569",
                      font=("Segoe UI", 8, "bold"), anchor="w")
        c.create_line(x1 + 3, 492, x1 + 78, 492, fill="#8b7355", width=5)
        c.create_arc(x1 + 3, 414, x1 + 160, 570, start=0, extent=90,
                     style="arc", outline="#9a866b", width=2)
        c.create_text(94, 402, text="DOOR", fill="#64748b",
                      font=("Segoe UI", 8, "bold"))

        # Window.
        c.create_rectangle(330, 22, 485, 39, fill="#bae6fd", outline="#64748b", width=2)
        c.create_line(407, 23, 407, 38, fill="#64748b", width=2)
        c.create_text(407, 52, text="WINDOW", fill="#64748b", font=("Segoe UI", 7, "bold"))

        # Router and ESP32 receiver labels/nodes.
        self._draw_device(125, 105, "WI-FI ROUTER", "#2563eb", "router")
        self._draw_device(700, 105, "ESP32 RECEIVER", "#0f766e", "esp")
        c.create_text(412, 91, text="WIRELESS CSI LINK",
                      fill="#64748b", font=("Segoe UI", 8, "bold"))

        # Rug.
        c.create_rectangle(255, 280, 535, 510, fill="#c7b9a5", outline="#a89a86", width=3)
        c.create_rectangle(267, 292, 523, 498, fill="#d9cdbb", outline="#b5a58f", width=2)
        for yy in range(310, 490, 22):
            c.create_line(275, yy, 515, yy, fill="#c6b79f", dash=(3, 5))

        # Dining table and chairs.
        c.create_rectangle(93, 220, 232, 310, fill="#9a7655", outline="#684b35", width=3)
        c.create_rectangle(105, 232, 220, 298, fill="#c39a6b", outline="#8a6646", width=2)
        for cx, cy in [(112, 207), (213, 207), (112, 323), (213, 323)]:
            c.create_rectangle(cx - 13, cy - 9, cx + 13, cy + 9,
                               fill="#64748b", outline="#475569", width=2)
        c.create_text(162, 266, text="DINING TABLE", fill="#5b4634",
                      font=("Segoe UI", 8, "bold"))

        # Sofa.
        c.create_rectangle(510, 185, 748, 290, fill="#64748b", outline="#334155", width=3)
        c.create_rectangle(522, 195, 736, 279, fill="#94a3b8", outline="#475569", width=2)
        c.create_line(628, 197, 628, 277, fill="#64748b", width=3)
        c.create_rectangle(530, 204, 615, 270, fill="#a8b5c5", outline="#64748b")
        c.create_rectangle(640, 204, 727, 270, fill="#a8b5c5", outline="#64748b")
        c.create_text(628, 300, text="SOFA", fill="#475569",
                      font=("Segoe UI", 8, "bold"))

        # Coffee table.
        c.create_rectangle(350, 350, 452, 420, fill="#8b6548", outline="#60452f", width=3)
        c.create_rectangle(359, 359, 443, 411, fill="#c59a70", outline="#8b6548", width=2)
        c.create_oval(385, 372, 418, 398, fill="#64748b", outline="#475569")
        c.create_text(401, 435, text="COFFEE TABLE", fill="#64748b",
                      font=("Segoe UI", 7, "bold"))

        # TV console.
        c.create_rectangle(560, 500, 735, 550, fill="#475569", outline="#1e293b", width=3)
        c.create_rectangle(595, 489, 700, 510, fill="#0f172a", outline="#334155", width=2)
        c.create_text(647, 530, text="TV UNIT", fill="#e2e8f0",
                      font=("Segoe UI", 8, "bold"))

        # Indoor plants.
        self._draw_plant(765, 355)
        self._draw_plant(285, 155)

        # Room title plaque.
        c.create_text(50, 63, text="LIVING ROOM  •  VIRTUAL FLOOR PLAN",
                      fill="#475569", font=("Segoe UI", 9, "bold"), anchor="w")

        # Right-side information panels.
        self._panel(820, 28, 1172, 165)
        self._panel(820, 178, 1172, 300)
        self._panel(820, 313, 1172, 578)

        c.create_text(842, 50, text="ACTIVITY STATUS", fill="#94a3b8",
                      font=("Segoe UI", 9, "bold"), anchor="w")
        c.create_text(842, 195, text="ROOM MONITORING", fill="#94a3b8",
                      font=("Segoe UI", 9, "bold"), anchor="w")
        c.create_text(842, 332, text="SYNTHETIC CSI SIGNAL", fill="#94a3b8",
                      font=("Segoe UI", 9, "bold"), anchor="w")
        c.create_text(842, 350, text="Illustrative amplitude trace  •  not measured hardware data",
                      fill="#64748b", font=("Segoe UI", 7), anchor="w")

        # Chart axes and grid.
        gx1, gy1, gx2, gy2 = 850, 382, 1145, 530
        for i in range(5):
            yy = gy1 + i * (gy2 - gy1) / 4
            c.create_line(gx1, yy, gx2, yy, fill="#263449", dash=(2, 4))
        c.create_line(gx1, gy1, gx1, gy2, fill="#64748b", width=1)
        c.create_line(gx1, gy2, gx2, gy2, fill="#64748b", width=1)
        c.create_text(gx1, 545, text="OLDER", fill="#64748b",
                      font=("Segoe UI", 7), anchor="w")
        c.create_text(gx2, 545, text="LATEST", fill="#64748b",
                      font=("Segoe UI", 7), anchor="e")
        c.create_text(844, gy1, text="1.0", fill="#64748b",
                      font=("Segoe UI", 7), anchor="e")
        c.create_text(844, gy2, text="0.0", fill="#64748b",
                      font=("Segoe UI", 7), anchor="e")

    def _draw_device(self, x, y, label, color, kind):
        c = self.canvas
        c.create_oval(x - 22, y - 18, x + 22, y + 18,
                      fill="#f8fafc", outline=color, width=3)
        if kind == "router":
            c.create_line(x - 8, y - 2, x - 13, y - 21, fill=color, width=3)
            c.create_line(x + 8, y - 2, x + 13, y - 21, fill=color, width=3)
            c.create_arc(x - 12, y - 13, x + 12, y + 12,
                         start=35, extent=110, style="arc", outline=color, width=2)
        else:
            c.create_rectangle(x - 12, y - 9, x + 12, y + 9,
                               fill=color, outline=color)
            for xx in range(-8, 9, 8):
                c.create_line(x + xx, y - 12, x + xx, y - 17, fill=color, width=2)
        c.create_text(x, y + 29, text=label, fill="#334155",
                      font=("Segoe UI", 8, "bold"))

    def _draw_plant(self, x, y):
        c = self.canvas
        c.create_rectangle(x - 13, y + 8, x + 13, y + 28,
                           fill="#a16245", outline="#713f2b", width=2)
        c.create_oval(x - 24, y - 18, x - 3, y + 10,
                      fill="#4d8b62", outline="#356b49")
        c.create_oval(x - 8, y - 30, x + 13, y + 8,
                      fill="#3f7d55", outline="#356b49")
        c.create_oval(x + 2, y - 17, x + 24, y + 11,
                      fill="#5b9b6c", outline="#356b49")

    def _panel(self, x1, y1, x2, y2):
        self.canvas.create_rectangle(
            x1, y1, x2, y2,
            fill="#111c2e", outline="#263449", width=1
        )

    def manual_activity(self, activity):
        self.stop_demo()
        self.set_activity(activity)

    def set_activity(self, activity):
        self.activity = activity
        self.route = []
        self.route_loop = False

        if activity == "empty":
            self.person_visible = False
            self.person_x, self.person_y = 240.0, 455.0

        elif activity == "entering":
            self.person_visible = True
            self.person_x, self.person_y = 5.0, 455.0
            self.route = [(155.0, 455.0), (245.0, 455.0)]

        elif activity == "walking":
            self.person_visible = True
            self.person_x, self.person_y = 220.0, 455.0
            self.route = [
                (320.0, 455.0), (415.0, 430.0), (525.0, 430.0),
                (585.0, 465.0), (460.0, 475.0), (330.0, 465.0),
                (220.0, 455.0)
            ]
            self.route_loop = True

        elif activity == "standing":
            self.person_visible = True
            self.person_x, self.person_y = 430.0, 455.0

        elif activity == "leaving":
            self.person_visible = True
            self.person_x, self.person_y = 430.0, 455.0
            self.route = [(270.0, 455.0), (150.0, 455.0), (5.0, 455.0)]

        self._update_dynamic_scene()

    def _move_person(self):
        if not self.person_visible or not self.route:
            return
        target_x, target_y = self.route[0]
        dx = target_x - self.person_x
        dy = target_y - self.person_y
        distance = math.hypot(dx, dy)
        speed = 3.0 if self.activity == "walking" else 3.6

        if distance <= speed:
            self.person_x, self.person_y = target_x, target_y
            self.route.pop(0)
            if not self.route and self.route_loop:
                self.route = [
                    (320.0, 455.0), (415.0, 430.0), (525.0, 430.0),
                    (585.0, 465.0), (460.0, 475.0), (330.0, 465.0),
                    (220.0, 455.0)
                ]
        else:
            self.person_x += dx / distance * speed
            self.person_y += dy / distance * speed

    def _draw_person(self):
        c = self.canvas
        x, y = self.person_x, self.person_y
        swing = math.sin(self.walk_phase) * (5 if self.activity in ("walking", "entering", "leaving") else 1)
        shirt = {
            "empty": "#64748b",
            "entering": "#0ea5e9",
            "walking": "#8b5cf6",
            "standing": "#059669",
            "leaving": "#d97706",
        }[self.activity]

        # Ground shadow.
        c.create_oval(x - 21, y - 5, x + 21, y + 7,
                      fill="#64748b", outline="", stipple="gray50", tags="dynamic")

        # Legs and shoes.
        c.create_line(x - 7, y - 28, x - 9 - swing, y - 5,
                      fill="#334155", width=8, capstyle=tk.ROUND, tags="dynamic")
        c.create_line(x + 7, y - 28, x + 9 + swing, y - 5,
                      fill="#334155", width=8, capstyle=tk.ROUND, tags="dynamic")
        c.create_line(x - 9 - swing, y - 5, x - 17 - swing, y - 3,
                      fill="#0f172a", width=7, capstyle=tk.ROUND, tags="dynamic")
        c.create_line(x + 9 + swing, y - 5, x + 17 + swing, y - 3,
                      fill="#0f172a", width=7, capstyle=tk.ROUND, tags="dynamic")

        # Arms.
        c.create_line(x - 13, y - 58, x - 22 - swing, y - 36,
                      fill="#d7a982", width=7, capstyle=tk.ROUND, tags="dynamic")
        c.create_line(x + 13, y - 58, x + 22 + swing, y - 36,
                      fill="#d7a982", width=7, capstyle=tk.ROUND, tags="dynamic")

        # Torso, neck, head and hair.
        c.create_polygon(
            x - 13, y - 61, x + 13, y - 61,
            x + 16, y - 31, x + 9, y - 26,
            x - 9, y - 26, x - 16, y - 31,
            fill=shirt, outline="#1e293b", width=2, tags="dynamic"
        )
        c.create_rectangle(x - 4, y - 68, x + 4, y - 59,
                           fill="#d7a982", outline="", tags="dynamic")
        c.create_oval(x - 11, y - 91, x + 11, y - 68,
                      fill="#e7bd98", outline="#9a6b4b", width=1, tags="dynamic")
        c.create_arc(x - 12, y - 94, x + 12, y - 70,
                     start=0, extent=180, style="pieslice",
                     fill="#334155", outline="#334155", tags="dynamic")
        c.create_oval(x - 4, y - 80, x - 2, y - 78,
                      fill="#1e293b", outline="", tags="dynamic")
        c.create_oval(x + 2, y - 80, x + 4, y - 78,
                      fill="#1e293b", outline="", tags="dynamic")

        c.create_text(x, y + 14, text="HUMAN",
                      fill="#334155", font=("Segoe UI", 7, "bold"), tags="dynamic")

    def _draw_signal_path(self):
        c = self.canvas
        color = self.ACTIVITIES[self.activity]["color"]
        if self.person_visible:
            points = [145, 105, self.person_x, self.person_y - 45, 680, 105]
            c.create_line(*points, fill=color, width=2, dash=(7, 5),
                          smooth=True, arrow=tk.LAST, tags="dynamic")
            pulse = 5 + (self.tick % 18)
            for extra in (0, 16, 32):
                radius = pulse + extra
                c.create_oval(
                    self.person_x - radius, self.person_y - 48 - radius,
                    self.person_x + radius, self.person_y - 48 + radius,
                    outline=color, width=1, dash=(3, 5), tags="dynamic"
                )
        else:
            c.create_line(145, 105, 680, 105, fill="#64748b",
                          width=2, dash=(7, 6), arrow=tk.LAST, tags="dynamic")

    def _draw_status_panel(self):
        c = self.canvas
        info = self.ACTIVITIES[self.activity]
        color = info["color"]
        c.create_oval(844, 75, 858, 89, fill=color, outline="", tags="dynamic")
        c.create_text(870, 82, text=info["label"], fill="#f8fafc",
                      font=("Segoe UI", 22, "bold"), anchor="w", tags="dynamic")
        person_text = "Person detected in room" if self.person_visible else "No person detected in room"
        c.create_text(844, 124, text=person_text, fill="#cbd5e1",
                      font=("Segoe UI", 10), anchor="w", tags="dynamic")
        mode = "AUTO DEMO RUNNING" if self.auto_demo else "MANUAL SCENARIO"
        c.create_text(1150, 145, text=mode, fill="#38bdf8",
                      font=("Segoe UI", 7, "bold"), anchor="e", tags="dynamic")

    def _draw_room_status(self):
        c = self.canvas
        labels = [
            ("ROUTER", "TRANSMITTER READY", "#60a5fa"),
            ("ESP32", "CSI RECEIVER (SIMULATED)", "#34d399"),
            ("HUMAN", "PRESENT" if self.person_visible else "ABSENT", self.ACTIVITIES[self.activity]["color"]),
        ]
        for i, (name, value, color) in enumerate(labels):
            yy = 224 + i * 25
            c.create_oval(844, yy - 4, 852, yy + 4, fill=color, outline="", tags="dynamic")
            c.create_text(862, yy, text=name, fill="#94a3b8",
                          font=("Segoe UI", 8, "bold"), anchor="w", tags="dynamic")
            c.create_text(1148, yy, text=value, fill="#e2e8f0",
                          font=("Segoe UI", 8), anchor="e", tags="dynamic")

    def _draw_csi_graph(self):
        c = self.canvas
        x1, y1, x2, y2 = 850, 382, 1145, 530
        points = []
        for i, value in enumerate(self.signal_history):
            x = x1 + i * (x2 - x1) / (len(self.signal_history) - 1)
            y = y2 - max(0.0, min(1.0, value)) * (y2 - y1)
            points.extend([x, y])
        if len(points) >= 4:
            c.create_line(*points, fill=self.ACTIVITIES[self.activity]["color"],
                          width=2, smooth=True, tags="dynamic")
        current = self.signal_history[-1]
        c.create_text(1150, 563, text=f"Synthetic signal level: {current:.2f}",
                      fill="#cbd5e1", font=("Segoe UI", 8), anchor="e", tags="dynamic")

    def _update_dynamic_scene(self):
        self.canvas.delete("dynamic")
        self._draw_signal_path()
        if self.person_visible:
            self._draw_person()
        self._draw_status_panel()
        self._draw_room_status()
        self._draw_csi_graph()

    def _animate(self):
        self.tick += 1
        self.walk_phase += 0.28
        self._move_person()

        level = self.ACTIVITIES[self.activity]["level"]
        # Illustrative signal pattern only; this is not captured CSI data.
        t = self.tick * 0.12
        variation = (
            0.20 * math.sin(t * (1.0 + level * 2.5))
            + 0.10 * math.sin(t * 2.7)
            + random.uniform(-0.055, 0.055)
        )
        signal = max(0.02, min(0.98, 0.28 + level * 0.48 + variation))
        self.signal_history.append(signal)

        self._update_dynamic_scene()
        self.root.after(60, self._animate)

    def toggle_demo(self):
        if self.auto_demo:
            self.stop_demo()
            self._update_dynamic_scene()
        else:
            self.auto_demo = True
            self.demo_index = 0
            self.header_status.config(text="●  AUTO DEMO RUNNING", fg="#34d399")
            self._run_demo_step()

    def _run_demo_step(self):
        if not self.auto_demo:
            return
        sequence = [
            ("empty", 2600),
            ("entering", 5200),
            ("walking", 7200),
            ("standing", 4000),
            ("leaving", 5600),
        ]
        activity, duration = sequence[self.demo_index]
        self.set_activity(activity)
        self.demo_index = (self.demo_index + 1) % len(sequence)
        self.demo_after_id = self.root.after(duration, self._run_demo_step)

    def stop_demo(self):
        self.auto_demo = False
        if self.demo_after_id is not None:
            try:
                self.root.after_cancel(self.demo_after_id)
            except tk.TclError:
                pass
            self.demo_after_id = None
        self.header_status.config(text="●  SIMULATION MODE", fg="#38bdf8")

    def reset_simulation(self):
        self.stop_demo()
        self.set_activity("empty")
        self.signal_history = deque([0.18] * 90, maxlen=90)
        self.header_status.config(text="●  SIMULATION MODE", fg="#38bdf8")
        self._update_dynamic_scene()


def main():
    root = tk.Tk()
    SmartHomeSimulation(root)
    root.mainloop()


if __name__ == "__main__":
    main()
