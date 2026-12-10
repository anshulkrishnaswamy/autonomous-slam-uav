"""Multi-pass survey planning.

A photogrammetry mission is several passes over the same ground, at different altitudes and at
oblique angles, each with enough overlap that every patch of surface is seen from many viewpoints.
This module lays those passes out and reports what the plan is supposed to give: strip spacing, frame
spacing, ground sample distance and the overlap it targets.

All of it is geometry on a flat-earth assumption: the footprint of a tilted camera over sloping ground
is a skewed quadrilateral, and this treats it as the rectangle of the same slant range. [ASSUMED]
"""
import numpy as np
from .camera import Camera, FOV_H, FOV_V

SITE = (2.0, 2.0, 48.0, 33.0)      # x0, y0, x1, y1 of the area to survey (m, world frame)
FWD_OVERLAP = 0.75                 # target overlap between consecutive frames along the strip
SIDE_OVERLAP = 0.65                # target overlap between neighbouring strips
TURN_MARGIN = 3.0                  # metres flown past the site edge before turning


class Pass:
    """One pass: an altitude, a camera tilt, a heading, and the strips that cover the site."""

    def __init__(self, name, z, pitch_deg, heading_deg, site=SITE,
                 fwd=FWD_OVERLAP, side=SIDE_OVERLAP):
        self.name = name
        self.z = float(z)
        self.pitch = float(pitch_deg)
        self.heading = float(heading_deg)
        self.site = site
        self.cam = Camera(pitch_deg=pitch_deg, yaw_deg=heading_deg)
        slant = self.z / max(np.cos(np.deg2rad(pitch_deg)), 0.2)
        self.along = float(2.0 * slant * np.tan(FOV_V / 2.0))
        self.across = float(2.0 * slant * np.tan(FOV_H / 2.0))
        self.frame_spacing = self.along * (1.0 - fwd)
        self.strip_spacing = self.across * (1.0 - side)
        self.gsd = float(slant / self.cam.f_px)

    def strips(self):
        """Strip centre lines: along the heading, stepped across it."""
        x0, y0, x1, y1 = self.site
        h = np.deg2rad(self.heading)
        ux, uy = np.cos(h), np.sin(h)          # along-track unit vector
        vx, vy = -uy, ux                       # across-track unit vector
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        # extent of the site along and across the heading
        corners = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float)
        a = (corners[:, 0] - cx) * ux + (corners[:, 1] - cy) * uy
        b = (corners[:, 0] - cx) * vx + (corners[:, 1] - cy) * vy
        a0, a1 = a.min() - TURN_MARGIN, a.max() + TURN_MARGIN
        b0, b1 = b.min(), b.max()
        n = max(1, int(np.ceil((b1 - b0) / self.strip_spacing)) + 1)
        lines = []
        for i in range(n):
            b = b0 + (b1 - b0) * (i / max(n - 1, 1))
            p0 = (cx + b * vx + a0 * ux, cy + b * vy + a0 * uy)
            p1 = (cx + b * vx + a1 * ux, cy + b * vy + a1 * uy)
            lines.append((p0, p1))
        return lines

    def waypoints(self):
        """Lawnmower waypoints: alternate strip direction so the aircraft does not fly back empty."""
        pts = []
        for i, (p0, p1) in enumerate(self.strips()):
            a, b = (p0, p1) if i % 2 == 0 else (p1, p0)
            ax, ay = self._clip(a)
            bx, by = self._clip(b)
            pts.append((ax, ay, self.z))
            pts.append((bx, by, self.z))
        return pts

    @staticmethod
    def _clip(p):
        """Keep waypoints inside the world footprint: the survey area plus its turn margin can
        reach past the edge, and flying to a waypoint outside the world is not a survey."""
        from .world import W, H, RES
        return (float(np.clip(p[0], 1.0, W * RES - 1.0)), float(np.clip(p[1], 1.0, H * RES - 1.0)))

    def describe(self):
        return dict(pass_name=self.name, altitude_m=self.z, pitch_deg=self.pitch, heading_deg=self.heading,
                    strips=len(self.strips()), gsd_mm=round(self.gsd * 1000.0, 1),
                    footprint_along_m=round(self.along, 1), footprint_across_m=round(self.across, 1),
                    frame_spacing_m=round(self.frame_spacing, 2), strip_spacing_m=round(self.strip_spacing, 2),
                    fwd_overlap_target=FWD_OVERLAP, side_overlap_target=SIDE_OVERLAP)


def standard_plan(site=SITE):
    """The passes this line of work flies: two nadir altitudes and three oblique passes.

    Nadir gives the clean plan view and the densest ground sample distance; the oblique passes are
    what put wall faces and structure sides into the set, from opposite directions so no face is only
    ever seen edge-on."""
    return [
        Pass("nadir-25m", 25.0, 0.0, 0.0, site),
        Pass("nadir-40m", 40.0, 0.0, 0.0, site),
        Pass("oblique-25m-x+", 25.0, 35.0, 0.0, site),
        Pass("oblique-25m-x-", 25.0, 35.0, 180.0, site),
        Pass("oblique-30m-y+", 30.0, 35.0, 90.0, site),
    ]
