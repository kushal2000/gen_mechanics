// feetech_hand.scad: printable parts for hand-grammar hands built from
// Feetech HL-3915-C001 (or the plastic-case HL-2915-C001) servos.
//
// A generated hand file (hand.scad) includes this library, can override any
// setting in the first block, and places the modules below with the
// grammar's frames (hand_sampler/cad). Units: millimetres.
//
// Servo frame S (every servo-local module): origin on the output axis at the
// case's mid-plane; X along the axis toward the driven horn, Y the servo's
// back, Z its 20 mm width (hand_sampler/cad/servo.py).
//
// How a joint is built: the servo's case sits in a housing in the part
// before the joint (side plates on the two horn faces, screwed through the
// case's far holes, a back wall, side walls). The part after the joint holds
// the horns in a yoke: a U (two arms on the horns and a bridge ahead of the
// case's swing), or one arm on the driven horn for a joint whose axis leans
// along the finger. Every part is its positive pieces, less the servo and
// screw keep-outs, less what its neighbours sweep over the joints' ranges.

// ---------------------------------------------------------------- settings
FIT = 0.1;          // printed socket around a servo case (Martin, 10/24: 0.1 mm a side)
PALM_FIT = 0.2;     // the palm's servo sockets (Martin, 12/01, the printed LEAP: "too tight, relax by like 0.1mm")
COVER_FIT = 0;      // a TPU fingertip cover's inside on its core, a side (0: a push fit, printed bores come out a
                    // little small; negative for a tighter grip)
BUTT_FIT = 0.6;     // in the palm, a slid-in case's end to the wall it stops at (Martin, 12/01: at FIT "the holes
                    // end up about 0.5mm offset"; the fingers' sockets fit); its back wall 1.5 mm
CASE_CLEAR = 0.5;   // a turning servo case to a printed part
PART_CLEAR = 1.0;   // two printed parts that turn against each other
WALL = 2.0;         // housing plates, back wall, bridge
ARM_GAP = 0;        // each yoke arm's inner face to its horn's face: the U 29 mm inside, snug (Martin, 11/04)
ARM_T = 3.0;        // each yoke arm, on either horn (4 x M2 x 4, counterbored; Martin, 11/03: both alike)
ARM_R = 9.5;        // an arm's disc around the axis
SCREW_LEN = 4.0;    // every M2 pan head: 4 mm of thread under a 3.5 mm head 1.4 mm tall (Martin, 12/01)
SCREW_GRIP = 1.1;   // plastic under a horn screw's head (Martin, 12/01: "make the counterbore deeper"; 12/03: support
                    // left in the deep ways lifts the heads, "just a tiny bit deeper ... or even less if we're tight
                    // already"; 1.3 until then): in the STEP the horn's disc is 2.5 mm at its holes (X 12.0-14.5,
                    // 0.5 mm off the case's face), so the screw's thread runs through all of it and its tip stops
                    // 0.1 mm short of the case; its head 1.0 mm under a crossing plate's face (3.5 mm: the next
                    // servo slides past it), 0.5 under a 3 mm arm's
HEAD_SEAT = 1.1;    // case screws: counterbore depth in the side plates (12/03, as SCREW_GRIP: 0.6 until then): 0.9 mm
                    // of plate under the head, 3.0 of a 4 mm screw in the case, whose wall is 3.5 mm on the driven
                    // face and 4.5 on the idler face before its hollow (the STEP)
SWEEP_STEP = 5;     // degrees between swept copies
CROSS_STEP = 10;    // the same about both joints of a crossing
HORN_REACH = 18.5;  // how far out along the axis the horns' clearance reaches (an arm's outer face and a gap)
PLUG_OUT = 9;       // a servo plug and its cable bend beyond the case face
WINDOW_R = 1.5;     // a connector window's and its plug's way's corners through the wall, rounded (Martin, 12/01)
ROUNDED = true;     // each part's outer edges rounded 0.8 mm on its body as a whole (so faces that
                    // run on from piece to piece stay flush): bodies/ holds the rounded bodies, made
                    // by hand_sampler.cad; false builds them sharp here (after changing a setting)
PLATE_ROUND = 3;    // the palm plate's corners
RIM_DEPTH = 4;      // a flange cup's rim along the case, for alignment (stops short of the sockets)
$fn = 40;

// ------------------------------------------------- the servo (HL-3915-C001)
CASE_X = [-11.5, 11.5];
CASE_Y = [-9.5, 24.5];
CASE_Z = [-10.0, 10.0];
HORN_R = 8.0;
DRIVEN_X = [11.5, 14.5];      // the horns' faces 29 mm apart (Martin, 11/04: 28.8-29; the 30 of 11/03 took in the screws' heads)
IDLER_X = [-14.5, -12.1];
HORN_HOLE_R = 6.0;            // 8 x M2 tapped on this radius, every 45 degrees from +Z
HEAD_R = 3.0;                 // the horns' centre screw heads, 6 mm across on the HLS2915M (Martin, 12/03; 5 on 11/04)
HEAD_X = 17.0;
HEAD_CLEAR = 6.6;             // their clearance hole through an arm, and their way in (Martin, 12/03: 1 mm wider; 5.6 from 11/04)
STUB_R = 2.5;                 // the idler stub (idler horn removed)
STUB_X = -14.0;
FAR_HOLES = [[22.5, -8.0], [22.5, 8.0]];   // (Y, Z) of the case holes the housings use
NEAR_HOLES = [[-7.5, -8.0], [-7.5, 8.0]];  // the holes by the horns (a flange takes them on the idler face)
CONN_Y = [6.1, 11.85];        // the 3-pin sockets, one in each Z face
CONN_X = [-7.7, -4.4];

M2_CLEAR = 2.4;
M2_HEAD = 4.4;                // pan head 3.5 mm, with room for a rough print (Martin, 12/01; 4.0 until then)
M2_PILOT = 1.7;
M3_CLEAR = 3.4;
M3_NUT = 5.7;                 // across flats (5.5), with room
M3_HEAD = 6.0;
M3_CS_R = 3.2;                // a countersunk M3's head (6 mm), with room: its 90 degree seat

// ------------------------------------------------------------------ helpers
module box_lh(lo, hi) translate(lo) cube([hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]]);

// a box from lo to hi whose four edges along axis k are rounded r (a pocket's inside corners in the palm)
module box_round(lo, hi, k, r) hull()
    for (u = [lo[(k + 1) % 3] + r, hi[(k + 1) % 3] - r], v = [lo[(k + 2) % 3] + r, hi[(k + 2) % 3] - r])
        translate(k == 0 ? [lo[0], u, v] : k == 1 ? [v, lo[1], u] : [u, v, lo[2]])
            rotate(k == 0 ? [0, 90, 0] : k == 1 ? [-90, 0, 0] : [0, 0, 0]) cylinder(r = r, h = hi[k] - lo[k], $fn = 24);

// pieces that join reach this far into each other, so no seam is left where they meet
REACH = 1.2;

// the convex hull of points, exactly (grown by g: a small cube at each point, for sweeps)
module hull_pts(pts, g = 0) {
    if (g == 0) hull() polyhedron(points = pts, faces = [[for (i = [0 : len(pts) - 1]) i]]);
    else hull() for (p = pts) translate(p) cube(2 * g, center = true);
}

// a cylinder along X from x0 to x1
module cyl_x(r, x0, x1) translate([x0, 0, 0]) rotate([0, 90, 0]) cylinder(r = r, h = x1 - x0);

// a cylinder along X through the point (0, y, z)
module cyl_x_at(y, z, r, x0, x1) translate([0, y, z]) cyl_x(r, x0, x1);

// children (ONE convex piece) swept about X from lo to hi degrees: chained
// hulls of rotated copies (a little more than the true sweep)
module sweep_x(lo, hi, step = SWEEP_STEP) {
    n = max(1, ceil((hi - lo) / step));
    for (k = [0 : n - 1]) hull() {
        rotate([lo + (hi - lo) * k / n, 0, 0]) children();
        rotate([lo + (hi - lo) * (k + 1) / n, 0, 0]) children();
    }
}

// children (ONE convex piece, in the second joint's S frame) swept about the
// second joint's X over lo2..hi2 and then, placed by T (that frame in the
// first joint's S frame), about the first joint's X over lo1..hi1: a
// crossing's two joints, coarser steps
module sweep_x2(T, lo1, hi1, lo2, hi2, step = CROSS_STEP) {
    n1 = max(1, ceil((hi1 - lo1) / step));
    n2 = max(1, ceil((hi2 - lo2) / step));
    for (k = [0 : n1 - 1], m = [0 : n2 - 1]) hull() {
        for (a = [lo1 + (hi1 - lo1) * k / n1, lo1 + (hi1 - lo1) * (k + 1) / n1],
             b = [lo2 + (hi2 - lo2) * m / n2, lo2 + (hi2 - lo2) * (m + 1) / n2])
            rotate([a, 0, 0]) multmatrix(T) rotate([b, 0, 0]) children();
    }
}

// --------------------------------------------------------- the servo itself
module servo_model(idler_horn = true) {
    color("dimgray") box_lh([CASE_X[0], CASE_Y[0], CASE_Z[0]], [CASE_X[1], CASE_Y[1], CASE_Z[1]]);
    color("silver") cyl_x(HORN_R, DRIVEN_X[0], DRIVEN_X[1]);
    color("black") cyl_x(HEAD_R, DRIVEN_X[1], HEAD_X);
    if (idler_horn) {
        color("silver") cyl_x(HORN_R, IDLER_X[0], IDLER_X[1]);
        color("black") cyl_x(HEAD_R, -HEAD_X, IDLER_X[0]);
    } else {
        color("silver") cyl_x(STUB_R, STUB_X, CASE_X[0]);
    }
}

// the arm screws a yoke takes (for the assembly pictures)
module arm_screws(single = false) {
    color("goldenrod") {
        for (a = [45, 135, 225, 315]) translate([ARM_X0 + SCREW_GRIP, HORN_HOLE_R * sin(a), HORN_HOLE_R * cos(a)]) {
            cyl_x(1.75, 0, 1.4); cyl_x(1.0, -SCREW_LEN, 0);
        }
        if (!single) for (a = [45, 135, 225, 315]) translate([-ARM_X0 - SCREW_GRIP, HORN_HOLE_R * sin(a), HORN_HOLE_R * cos(a)]) {
            cyl_x(1.75, -1.4, 0); cyl_x(1.0, 0, SCREW_LEN);
        }
    }
}

// the case screws a cradle takes (a flange: the four on the idler face)
module case_screws(flange = false) {
    color("goldenrod") for (yz = flange ? concat(FAR_HOLES, NEAR_HOLES) : FAR_HOLES, s = flange ? [-1] : [-1, 1])
        translate([s * (HOUSING_X - HEAD_SEAT), yz[0], yz[1]]) {
            if (s > 0) { cyl_x(1.75, 0, 1.4); cyl_x(1.0, -SCREW_LEN, 0); }
            else { cyl_x(1.75, -1.4, 0); cyl_x(1.0, 0, SCREW_LEN); }
        }
}

// the case grown by g (a convex piece: what a turning case sweeps), its edges
// along the axis grown round, so its corners reach g farther as they turn, as
// the grammar budgets (a box grown by g reached 0.2 mm into every U's bridge)
module case_box(g = 0) {
    if (g <= 0) box_lh([CASE_X[0], CASE_Y[0], CASE_Z[0]], [CASE_X[1], CASE_Y[1], CASE_Z[1]]);
    else hull() for (y = CASE_Y, z = CASE_Z) translate([0, y, z]) cyl_x(g, CASE_X[0] - g, CASE_X[1] + g, $fn = 8);
}

// ------------------------------------------- the housing (part before a joint)
SOCKET_WALL = 1.2;                           // a socket's thin walls on the case's 34 x 23 faces
HOUSING_X = CASE_X[1] + FIT + WALL;          // its side plates' outer faces (the case screws go through)
HOUSING_Y = CASE_Y[1] + FIT + WALL;          // its back wall's outer face
HOUSING_Z = CASE_Z[1] + FIT + SOCKET_WALL;   // its thin walls' outer faces
SOCKET_Y0 = FAR_HOLES[0][0] - 5.5;           // where a socket starts: just ahead of the far screws' bosses

// a box around the case (convex; the keep-outs hollow it): side plates,
// back wall, side walls, open at the front
module housing_box(g = 0) box_lh([-HOUSING_X - g, CASE_Y[0] - g, -HOUSING_Z - g], [HOUSING_X + g, HOUSING_Y + g, HOUSING_Z + g]);

// a cradle (bracket-frame links, the palm): a socket the case's back end
// slides into (0.1 mm a side), its two plates as far as the far screws'
// bosses, thin walls on the other two faces, the back plate (convex; the
// case's keep-out hollows it)
module cradle_socket(g = 0) box_lh([-HOUSING_X - g, SOCKET_Y0 - g, -HOUSING_Z - g], [HOUSING_X + g, HOUSING_Y + g, HOUSING_Z + g]);

// a flange cup: a servo whose idler horn is off (a one-arm yoke on its driven
// horn) is held by its idler face, nothing round a horn: a 2 mm plate with
// that face's four holes and the stub's, and a thin rim RIM_DEPTH along the
// case for alignment (0.1 mm a side); the case slides in along its axis
FLANGE_Y = [CASE_Y[0] - FIT - SOCKET_WALL, CASE_Y[1] + FIT + SOCKET_WALL];
module flange_cup(g = 0) box_lh([-HOUSING_X - g, FLANGE_Y[0] - g, -HOUSING_Z - g], [CASE_X[0] + RIM_DEPTH + g, FLANGE_Y[1] + g, HOUSING_Z + g]);

// a link's connector between two rectangles, each given as a frame (origin
// at its centre, its plane the frame's y-z) and a size: their hull, solid (a
// slicer's infill keeps it light; a hollow one opened wherever a servo's
// keep-out or a sweep crossed it). Its sides start exactly on the rectangles,
// so they run on from the faces they meet without a step; each end reaches
// `ea` / `eb` into the piece it meets, as a copy of its rectangle that much
// smaller all round (inside that piece, one solid with it)
module tube(A, sa, B, sb, g = 0, ea = 0, eb = 0) {
    function corners(M, sz, d, e) = [for (sy = [-1, 1], sz2 = [-1, 1])
        let(p = M * [0, sy * (sz[0] / 2 + d), sz2 * (sz[1] / 2 + d), 1]) [p[0], p[1], p[2]] + e];
    ca = [A[0][3], A[1][3], A[2][3]];
    cb = [B[0][3], B[1][3], B[2][3]];
    len = norm(cb - ca);
    u = len > 0 ? (cb - ca) / len : [0, 0, 0];
    hull_pts(concat(corners(A, sa, g, [0, 0, 0]), corners(A, sa, g - ea, -u * ea),
                    corners(B, sb, g, [0, 0, 0]), corners(B, sb, g - eb, u * eb)));
}

// gussets (Martin, 10/26: stiffen the inside corners of the L pieces, 45
// degrees, then bigger): triangles GUSSET a leg, in the layers beside the
// servo where an L's corner is open (the case fills it in between): a
// socket's side plates, a U's arms (none round a flange cup: they had nothing
// to hold there; 10/28); each its own module call, one convex piece (a sweep
// hulls each piece). Each reaches REACH into both pieces it joins
// (`gusset_tri`), so it is one solid with them
GUSSET = 16;

// a gusset's triangle in its own (u, v) plane: the corner at the origin, a
// leg L along u and one along v, moved REACH back into both pieces (its 45
// degree face stays where it was)
function gusset_tri(L) = [[-REACH, -REACH], [L + REACH, -REACH], [-REACH, L + REACH]];

// a triangle (three (y, z) points) as a prism along x from x0 to x1, grown by g
module tri_prism(p0, p1, p2, x0, x1, g = 0) hull_pts([for (p = [p0, p1, p2], x = [x0, x1]) [x, p[0], p[1]]], g);

// a socket whose connector lands on its Z side `face` (+1 / -1): in side
// plate `s`'s layer (+1 / -1), the corner between the connector's plate and
// the socket's front face; its 45-degree face stays clear of the horn's
// keyhole (HORN_R + PART_CLEAR round the axis), so at most about 14.9 mm a leg
module socket_gusset(face, s, L = GUSSET, g = 0) {
    zf = face > 0 ? HOUSING_Z : -HOUSING_Z;
    l = min(L, SOCKET_Y0 + HOUSING_Z - sqrt(2) * (HORN_R + PART_CLEAR + 0.5));
    t = [for (q = gusset_tri(l)) [SOCKET_Y0 - q[0], zf - face * q[1]]];    // u along the connector, v down the socket's front
    tri_prism(t[0], t[1], t[2], s > 0 ? CASE_X[1] + FIT : -HOUSING_X, s > 0 ? HOUSING_X : CASE_X[0] - FIT, g);
}


// what a housing leaves empty: the case and its way in from the front, the
// horns (or the idler stub) and their way in, the four case screws, the
// connector windows and the room for a plug in each (every servo is
// daisy-chained: a cable in both sockets)
// (`channel`: how far ahead of the case its way in is kept clear: a closed
// housing's servo slides in from the front; a cradle's, open on two more
// sides, only needs its own front clear. `back`: the case's way in from
// behind instead, for a crossing's servo standing in the palm's open back;
// it goes in with its finger on, the finger up through its pocket; `fit`:
// the socket's play a side, `PALM_FIT` in the palm; `butt`: at the end the
// case stops at, `BUTT_FIT` in the palm)
module housing_keepout(single = false, channel = 80, back = 0, fit = FIT, butt = FIT) {
    box_lh([CASE_X[0] - fit, CASE_Y[0] - (channel > 0 ? channel : butt), CASE_Z[0] - fit],
           [CASE_X[1] + fit, CASE_Y[1] + (back > 0 ? back : butt), CASE_Z[1] + fit]);
    // the driven horn: a keyhole through the plate, open to the front (or the back, the case's way in)
    hull() for (y = [-channel, 0, back]) translate([0, y, 0]) cyl_x(HORN_R + PART_CLEAR, DRIVEN_X[0] - FIT, HORN_REACH);
    if (single) {
        // the idler stub, just past its end
        hull() for (y = [-channel, 0, back]) translate([0, y, 0]) cyl_x(STUB_R + 0.4, STUB_X - 1, CASE_X[0] + FIT);
    } else {
        hull() for (y = [-channel, 0, back]) translate([0, y, 0]) cyl_x(HORN_R + PART_CLEAR, -HORN_REACH, -(DRIVEN_X[0] - FIT));
    }
    // case screws through both side plates, heads seated HEAD_SEAT deep
    for (yz = FAR_HOLES, s = [-1, 1]) {
        cyl_x_at(yz[0], yz[1], M2_CLEAR / 2, s > 0 ? CASE_X[1] : -HOUSING_X - 3, s > 0 ? HOUSING_X + 3 : CASE_X[0]);
        cyl_x_at(yz[0], yz[1], M2_HEAD / 2, s > 0 ? HOUSING_X - HEAD_SEAT : -HOUSING_X - 3, s > 0 ? HOUSING_X + 3 : -(HOUSING_X - HEAD_SEAT));
    }
    plug_rooms();
}

// the connector windows through both side walls and the plug's room beyond each
module plug_rooms() for (s = [-1, 1])
    box_round([CONN_X[0] - 1.5, CONN_Y[0] - 1.3, s > 0 ? CASE_Z[1] - 2 : -CASE_Z[1] - PLUG_OUT],
              [CONN_X[1] + 1.5, CONN_Y[1] + 1.3, s > 0 ? CASE_Z[1] + PLUG_OUT : CASE_Z[0] + 2], 2, WINDOW_R);

// a plug's way out of its room on Z face `face` (+1 / -1), over the housing's
// wall, along axis k (0: X, 1: Y) toward s (+1 / -1), `len` past the room:
// where a link's connector lands on that face and buries the room (Martin,
// 12/02: "both ports on every motor must be accessible")
module plug_way(face, k, s, len) {
    lo = [CONN_X[0] - 1.5, CONN_Y[0] - 1.3, face > 0 ? HOUSING_Z : -CASE_Z[1] - PLUG_OUT];
    hi = [CONN_X[1] + 1.5, CONN_Y[1] + 1.3, face > 0 ? CASE_Z[1] + PLUG_OUT : -HOUSING_Z];
    box_round([for (i = [0 : 2]) i == k && s < 0 ? lo[i] - len : lo[i]],
              [for (i = [0 : 2]) i == k && s > 0 ? hi[i] + len : hi[i]], k, WINDOW_R);
}

// what a flange cup leaves empty: the case and its way in along its axis, the
// idler stub, the idler face's four screws (heads seated HEAD_SEAT deep), the
// connector windows and the plugs' rooms
module flange_keepout() {
    box_lh([CASE_X[0] - FIT, CASE_Y[0] - FIT, CASE_Z[0] - FIT], [CASE_X[1] + 30, CASE_Y[1] + FIT, CASE_Z[1] + FIT]);
    cyl_x(STUB_R + 0.4, -HORN_REACH, CASE_X[0] + FIT);
    for (yz = concat(FAR_HOLES, NEAR_HOLES)) {
        cyl_x_at(yz[0], yz[1], M2_CLEAR / 2, -HOUSING_X - 3, CASE_X[0]);
        cyl_x_at(yz[0], yz[1], M2_HEAD / 2, -HOUSING_X - 3, -(HOUSING_X - HEAD_SEAT));
    }
    plug_rooms();
}

// a screwdriver's way to the case screws, `reach` out from the side plates
// (a flange: from its plate, for the idler face's four) cut through the
// part's own plate, connector and bridge, never through another servo's
// housing
module case_screw_tunnels(reach = 30, flange = false) {
    if (flange) for (yz = concat(FAR_HOLES, NEAR_HOLES)) cyl_x_at(yz[0], yz[1], 1.9, -HOUSING_X - reach, -HOUSING_X);
    else for (yz = FAR_HOLES, s = [-1, 1])
        cyl_x_at(yz[0], yz[1], 1.9, s > 0 ? HOUSING_X : -HOUSING_X - reach, s > 0 ? HOUSING_X + reach : -HOUSING_X);
}

// ----------------------------------------------- the yoke (part after a joint)
ARM_X0 = DRIVEN_X[1] + ARM_GAP;              // both arms' inner faces (on the horns' faces, +/-14.5)

// an arm's disc (convex): s = +1 the driven arm, -1 the idler arm
module arm_disc(s, g = 0) {
    t = ARM_T;
    if (s > 0) cyl_x(ARM_R + g, ARM_X0 - g, ARM_X0 + t + g);
    else cyl_x(ARM_R + g, -ARM_X0 - t - g, -ARM_X0 + g);
}

// the slab an arm lies in (for clipping the bridge into the arm's outline)
module arm_slab(s, g = 0) {
    t = ARM_T;
    if (s > 0) box_lh([ARM_X0 - g, -200, -200], [ARM_X0 + t + g, 200, 200]);
    else box_lh([-ARM_X0 - t - g, -200, -200], [-ARM_X0 + g, 200, 200]);
}

// what an arm leaves empty: the centre screw head through it, the four horn
// screws through SCREW_GRIP of it (a 3 mm arm left 1 mm of a 4 mm screw in
// the horn), each head in its own counterbore out to 1 mm past the arm's face
// (a crossing's 3.5 mm plate too: the heads flush, the plate whole between
// them), and from there the screwdriver's way in through whatever else is
// there: one rounded rectangle round the four heads and the centre (Martin,
// 12/01: four round ways and a centre one through a wall were "awkward, just
// make it one large contour"; only for a way through, not the counterbores)
SCREWDRIVER_REACH = 25;
module arm_keepout(s, holes, merged = true) {
    t = ARM_T;
    x0 = s > 0 ? ARM_X0 - 1 : -ARM_X0 - t - SCREWDRIVER_REACH;
    x1 = s > 0 ? ARM_X0 + t + SCREWDRIVER_REACH : -ARM_X0 + 1;
    xa0 = s > 0 ? ARM_X0 - 1 : -ARM_X0 - t;            // the arm's own thickness
    xa1 = s > 0 ? ARM_X0 + t : -ARM_X0 + 1;
    xg0 = s > 0 ? ARM_X0 + SCREW_GRIP : x0;            // the counterbores: from SCREW_GRIP into the arm
    xg1 = s > 0 ? x1 : -ARM_X0 - SCREW_GRIP;
    xw0 = s > 0 ? ARM_X0 + t + 1 : x0;                 // the way through: from 1 mm past the arm's face
    xw1 = s > 0 ? x1 : -ARM_X0 - t - 1;
    cyl_x(HEAD_CLEAR / 2, xa0, xa1);
    for (a = holes) cyl_x_at(HORN_HOLE_R * sin(a), HORN_HOLE_R * cos(a), M2_CLEAR / 2, xa0, xa1);
    cyl_x(HEAD_CLEAR / 2, xg0, xg1);
    for (a = holes) cyl_x_at(HORN_HOLE_R * sin(a), HORN_HOLE_R * cos(a), M2_HEAD / 2, xg0, xg1);
    // the way through: a rectangle square to the servo round every head the arm takes, its corners rounded as
    // the heads (Martin, 12/01: the hull of an uneven set of four, the other square's 270 among them, came out
    // "wonky and not square like the others"); round ways, as above, where it would reach a case screw's boss
    hy = max([for (a = holes) abs(HORN_HOLE_R * sin(a))]);
    hz = max([for (a = holes) abs(HORN_HOLE_R * cos(a))]);
    if (merged) hull() {
        cyl_x(HEAD_CLEAR / 2, xw0, xw1);
        for (sy = [-1, 1], sz = [-1, 1]) cyl_x_at(sy * hy, sz * hz, M2_HEAD / 2, xw0, xw1);
    }
}

// ------------------------------------------------------------- the palm
// The palm is a tray: a plate whose face stands a few mm over the base
// servos' tops (Martin, 10/29: their case screws' screwdrivers pass under
// it), one wall round its edge, a grid of ribs under the face (10/30), the
// servos screwed into housings under it, each finger turning in a pocket;
// open at the back (PLATE_HALF below its mid-plane)
PALM_FACE = 13.5;   // the plate's face: 3.5 mm over the base servos' tops (the grammar's palm face less a wall)
POST_R = 4.5;       // a post round each of the column's screws

// the palm plate: an outline (y, z) extruded over the plate's thickness
module plate(outline, x0, x1) translate([x0, 0, 0]) rotate([0, 90, 0]) linear_extrude(height = x1 - x0)
    offset(r = PLATE_ROUND) offset(delta = -PLATE_ROUND) polygon([for (p = outline) [-p[1], p[0]]]);

// a polygon (points (y, z); paths: its outline and holes) as a prism along x
// from x0 to x1, grown by g (the tray's fills between its walls)
module prism_yz(points, paths, x0, x1, g = 0) translate([x0 - g, 0, 0]) rotate([0, 90, 0])
    linear_extrude(height = x1 - x0 + 2 * g) offset(delta = g) polygon([for (p = points) [-p[1], p[0]]], paths);

// a countersunk M3 from the face at x = top, `depth` down (its head flush with the face)
module cs_m3(top, depth) {
    cyl_x(M3_CLEAR / 2, top - depth, top + 1);
    translate([top - (M3_CS_R - M3_CLEAR / 2), 0, 0]) rotate([0, 90, 0])
        cylinder(r1 = M3_CLEAR / 2, r2 = M3_CS_R, h = M3_CS_R - M3_CLEAR / 2 + 0.01);
    cyl_x(M3_CS_R, top, top + 1);
}

// a screw from the palm's face through its plate and a post into the mount's column
module column_screw(y, z) translate([0, y, z]) cs_m3(PALM_FACE, PALM_FACE + PLATE_HALF + 1);

// ------------------------------------------------------- the bay and the mount
// The bay frame: x along the palm normal (toward the palm), y along the bay's
// long axis, z across it; its origin on the mount's axis at the bay floor's
// outer face (where the arm's flange is). (cy, cz): the bay's centre.
PLATE_HALF = 12;
BAY_L = 76;  BAY_W = 60;  BAY_D = 22;
BAY_FLOOR = 4.5;  BAY_WALL = 2.0;  BAY_LID = 3.0;  STANDOFF = 4.0;
SKIRT_T = 3.0;  SKIRT_H = 3.5;  SKIRT_FIT = 0.2;
SKIRT_SCREWS_Z = [-20, 20];             // horizontal M3 screws through the skirt's short sides
MOUNT_TOP = 40;                         // the palm's back face, from the bay floor's outer face
COLUMN_R = 20;  BORE_R = 7;                // the cables' bore: seven PicoBlade cables, one plug at a time
BOARD = [69.5, 38.0, 1.6];
BOARD_HOLES = [[2.6, 2.6], [66.9, 2.6], [2.6, 35.4], [66.9, 35.4]];
USB_Z = [7.1, 17.1];  USB_H = 4.4;      // board y range and height above the board
XT30_Z = [16.8, 31.2];  XT30_H = 6.1;
ISO_BOLT_ANGLES = [45, 135, 225, 315];  // check against your robot's flange drawing
ISO_PIN_ANGLE = 0;
ISO_R = [15.75, 25.0];                  // ISO 9409-1-31.5 (M5) to -50 (M6) bolt circles
SLOT_W = 6.6;  PIN_W = 6.2;

function board_yz(cy, cz, p) = [cy - BOARD[0] / 2 + p[0], cz - BOARD[1] / 2 + p[1]];

module bay_cup(cy, cz) {
    top = BAY_D - BAY_LID;               // the cup's rim, under the lid
    bx0 = BAY_FLOOR + STANDOFF;          // the board's underside
    difference() {
        union() {
            box_lh([0, cy - BAY_L / 2, cz - BAY_W / 2], [top, cy + BAY_L / 2, cz + BAY_W / 2]);
        }
        // the inside, with bosses left for the skirt screws
        difference() {
            box_lh([BAY_FLOOR, cy - BAY_L / 2 + BAY_WALL, cz - BAY_W / 2 + BAY_WALL], [top + 1, cy + BAY_L / 2 - BAY_WALL, cz + BAY_W / 2 - BAY_WALL]);
            for (sy = [-1, 1], z = SKIRT_SCREWS_Z)
                box_lh([top - 7, sy > 0 ? cy + BAY_L / 2 - BAY_WALL - 6 : cy - BAY_L / 2, cz + z - 4],
                       [top + 1, sy > 0 ? cy + BAY_L / 2 : cy - BAY_L / 2 + BAY_WALL + 6, cz + z + 4]);
        }
        // skirt screws (M3, self-tapping into the bosses)
        for (sy = [-1, 1], z = SKIRT_SCREWS_Z)
            translate([top - SKIRT_H / 2, sy > 0 ? cy + BAY_L / 2 + 1 : cy - BAY_L / 2 - 1, cz + z])
                rotate([sy > 0 ? 90 : -90, 0, 0]) cylinder(r = 1.3, h = 9);
        // the arm's flange: radial slots for both ISO bolt circles (button heads inside), the pin's slot
        for (a = ISO_BOLT_ANGLES) hull() for (r = ISO_R) translate([-1, r * cos(a), r * sin(a)]) rotate([0, 90, 0]) cylinder(r = SLOT_W / 2, h = BAY_FLOOR + 2);
        hull() for (r = ISO_R) translate([-1, r * cos(ISO_PIN_ANGLE), r * sin(ISO_PIN_ANGLE)]) rotate([0, 90, 0]) cylinder(r = PIN_W / 2, h = BAY_FLOOR - 1.5);
        // the board's ports: USB-C and XT30 through the short wall at the board's left edge
        for (w = [[USB_Z, USB_H], [XT30_Z, XT30_H]])
            box_lh([bx0 - 0.5, cy - BAY_L / 2 - 1, cz - BOARD[1] / 2 + w[0][0]], [bx0 + BOARD[2] + w[1], cy - BAY_L / 2 + BAY_WALL + 1, cz - BOARD[1] / 2 + w[0][1]]);
    }
    // the board's standoffs, M2 pilots
    for (h = BOARD_HOLES) let(p = board_yz(cy, cz, h)) difference() {
        translate([BAY_FLOOR - 0.01, p[0], p[1]]) rotate([0, 90, 0]) cylinder(r = 3, h = STANDOFF + 0.01);
        translate([BAY_FLOOR - 3, p[0], p[1]]) rotate([0, 90, 0]) cylinder(r = M2_PILOT / 2, h = STANDOFF + 4);
    }
}

// the board where it sits (for the preview)
module board_model(cy, cz) {
    color("darkgreen") translate([BAY_FLOOR + STANDOFF, cy - BOARD[0] / 2, cz - BOARD[1] / 2]) cube([BOARD[2], BOARD[0], BOARD[1]]);
}

// the lid, its skirt over the cup's rim, the column up to the palm's back
// face; a bore for the cables; screw holes for the column's top (`screws`:
// [y, z] in the bay frame, M3 self-tapping from the palm's split plane)
module mount(cy, cz, screws, bore = [0, 0]) {
    top = BAY_D - BAY_LID;
    difference() {
        union() {
            box_lh([top, cy - BAY_L / 2 - SKIRT_FIT - SKIRT_T, cz - BAY_W / 2 - SKIRT_FIT - SKIRT_T], [BAY_D, cy + BAY_L / 2 + SKIRT_FIT + SKIRT_T, cz + BAY_W / 2 + SKIRT_FIT + SKIRT_T]);
            box_lh([top - SKIRT_H, cy - BAY_L / 2 - SKIRT_FIT - SKIRT_T, cz - BAY_W / 2 - SKIRT_FIT - SKIRT_T], [top, cy + BAY_L / 2 + SKIRT_FIT + SKIRT_T, cz + BAY_W / 2 + SKIRT_FIT + SKIRT_T]);
            cyl_x(COLUMN_R, BAY_D - 0.01, MOUNT_TOP);
        }
        box_lh([top - SKIRT_H - 1, cy - BAY_L / 2 - SKIRT_FIT, cz - BAY_W / 2 - SKIRT_FIT], [top + 0.01, cy + BAY_L / 2 + SKIRT_FIT, cz + BAY_W / 2 + SKIRT_FIT]);
        translate([0, bore[0], bore[1]]) cyl_x(BORE_R, top - 1, MOUNT_TOP + 1);
        for (sy = [-1, 1], z = SKIRT_SCREWS_Z)
            translate([top - SKIRT_H / 2, sy > 0 ? cy + BAY_L / 2 - 1 : cy - BAY_L / 2 + 1, cz + z])
                rotate([sy > 0 ? -90 : 90, 0, 0]) cylinder(r = M3_CLEAR / 2, h = 10);
        for (q = screws) translate([MOUNT_TOP - 12, q[0], q[1]]) rotate([0, 90, 0]) cylinder(r = 1.3, h = 13);
    }
}
