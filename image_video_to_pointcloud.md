# From One Image or a Video to a Colored 3D Point Cloud (and the Camera Trajectory)

**The problem.** You have a photo and want a **colored 3D point cloud** of the scene. The obvious first idea is:

1. run a monocular depth network,
2. note that every pixel now has a color and a depth,
3. "project it back" into 3D.

That works, and this note shows exactly how. But it hides two guesses. The first is the camera's field of view, for example "assume 90°". The second is what the depth network's numbers actually mean.

Then the problem gets bigger. Instead of one image you have a **video**, and you want both the colored cloud **and the camera trajectory**: where the camera was and which way it pointed in every frame. Now we need to answer:

- What does a video buy you over one image? Coverage is obvious. What about **scale**?
- Do you still do "depth, then back-project"? If so, how do you put frames taken from different places into one shared 3D space?
- Or do you use **Structure-from-Motion (SfM)**, **SLAM**, or the newer **feed-forward 3D networks** such as **VGGT**?

The note assumes linear algebra (matrices, rotations, least squares) and almost no computer vision. It builds the camera model from scratch, then walks through the four families of methods used in practice. It ends with a deep dive into **VGGT**, the CVPR 2025 Best Paper, which turns most of this pipeline into a single transformer forward pass.

**Short answer, so you know where we are going:**

- **One image.** Depth + back-projection is right. But use a model that predicts **metric depth *and* the camera's field of view** (Depth Pro, UniDepth, MoGe-2) rather than relative depth plus a guessed 90°. Otherwise the geometry gets *warped*, not just mis-scaled.
- **Video.** You gain coverage, true geometric depth from *parallax*, one *consistent* scale across all frames, and the ability to estimate the intrinsics from the footage itself. You do **not** automatically gain *metric* scale. A single moving camera can't tell a small world from a big one.
- **Methods for video**, from oldest to newest:
  - **A.** classical SfM + Multi-View Stereo (COLMAP);
  - **B.** visual SLAM (ORB-SLAM3, DROID-SLAM);
  - **C.** monocular depth *anchored* by camera poses from A or B (your idea, done right; MegaSaM);
  - **D.** feed-forward 3D foundation models (DUSt3R → **VGGT**), which output cameras, depth, and points for all frames in about a second.

---

## Table of Contents

- [1. Setup and Notation](#1-setup-and-notation)
- [2. Camera Basics: How 3D Becomes 2D, and Back](#2-camera-basics-how-3d-becomes-2d-and-back)
  - [2.1 The pinhole camera](#21-the-pinhole-camera)
  - [2.2 The intrinsics matrix and the field of view](#22-the-intrinsics-matrix-and-the-field-of-view)
  - [2.3 Back-projection: pixel plus depth gives a 3D point](#23-back-projection-pixel-plus-depth-gives-a-3d-point)
  - [2.4 Extrinsics: where the camera is](#24-extrinsics-where-the-camera-is)
  - [2.5 A worked example](#25-a-worked-example)
  - [2.6 Plücker coordinates for camera conditioning](#26-plücker-coordinates-for-camera-conditioning)
- [3. One Image to a Colored Point Cloud](#3-one-image-to-a-colored-point-cloud)
  - [3.1 The baseline pipeline, made precise](#31-the-baseline-pipeline-made-precise)
  - [3.2 What a depth network actually outputs: relative vs. metric depth](#32-what-a-depth-network-actually-outputs-relative-vs-metric-depth)
  - [3.3 Guessing the field of view: what goes wrong](#33-guessing-the-field-of-view-what-goes-wrong)
  - [3.4 Doing better: models that also predict the camera](#34-doing-better-models-that-also-predict-the-camera)
  - [3.5 Practical clean-up](#35-practical-clean-up)
  - [3.6 What one image fundamentally cannot give you](#36-what-one-image-fundamentally-cannot-give-you)
- [4. What a Video Buys You](#4-what-a-video-buys-you)
  - [4.1 Coverage](#41-coverage)
  - [4.2 Parallax: geometry from measurement instead of priors](#42-parallax-geometry-from-measurement-instead-of-priors)
  - [4.3 Scale: consistent, but still not metric](#43-scale-consistent-but-still-not-metric)
  - [4.4 Intrinsics from the video itself](#44-intrinsics-from-the-video-itself)
  - [4.5 Many looks at each point](#45-many-looks-at-each-point)
  - [4.6 The new unknown, and new failure modes](#46-the-new-unknown-and-new-failure-modes)
  - [4.7 Gravity alignment: which way is up?](#47-gravity-alignment-which-way-is-up)
- [5. The Multi-View Geometry Toolkit](#5-the-multi-view-geometry-toolkit)
  - [5.1 Correspondences: the same point in two frames](#51-correspondences-the-same-point-in-two-frames)
  - [5.2 RANSAC: fitting when many matches are wrong](#52-ransac-fitting-when-many-matches-are-wrong)
  - [5.3 Epipolar geometry and the essential matrix](#53-epipolar-geometry-and-the-essential-matrix)
  - [5.4 Triangulation](#54-triangulation)
  - [5.5 PnP: locating a new camera against known 3D points](#55-pnp-locating-a-new-camera-against-known-3d-points)
  - [5.6 Bundle adjustment: the joint refinement](#56-bundle-adjustment-the-joint-refinement)
- [6. Family A: Classical Structure-from-Motion + Multi-View Stereo](#6-family-a-classical-structure-from-motion--multi-view-stereo)
  - [6.1 Incremental SfM on a video](#61-incremental-sfm-on-a-video)
  - [6.2 Global SfM](#62-global-sfm)
  - [6.3 Densifying: Multi-View Stereo and fusion](#63-densifying-multi-view-stereo-and-fusion)
  - [6.4 Strengths and failure modes](#64-strengths-and-failure-modes)
- [7. Family B: Visual SLAM and Visual Odometry](#7-family-b-visual-slam-and-visual-odometry)
  - [7.1 Tracking, mapping, loop closure](#71-tracking-mapping-loop-closure)
  - [7.2 Feature-based, direct, and learned SLAM](#72-feature-based-direct-and-learned-slam)
  - [7.3 Adding an IMU for metric scale](#73-adding-an-imu-for-metric-scale)
- [8. Family C: Monocular Depth Priors + Poses](#8-family-c-monocular-depth-priors--poses)
  - [8.1 The algorithm, step by step](#81-the-algorithm-step-by-step)
  - [8.2 Aligning each depth map to the shared scale](#82-aligning-each-depth-map-to-the-shared-scale)
  - [8.3 Fusing many depth maps into one cloud](#83-fusing-many-depth-maps-into-one-cloud)
  - [8.4 Consistent video depth and MegaSaM](#84-consistent-video-depth-and-megasam)
  - [8.5 Moving objects](#85-moving-objects)
- [9. Family D: Feed-Forward 3D Foundation Models](#9-family-d-feed-forward-3d-foundation-models)
  - [9.1 The point-map idea](#91-the-point-map-idea)
  - [9.2 DUSt3R and MASt3R: two views at a time](#92-dust3r-and-mast3r-two-views-at-a-time)
  - [9.3 From pairs to many views](#93-from-pairs-to-many-views)
- [10. VGGT in Depth](#10-vggt-in-depth)
  - [10.1 The big idea](#101-the-big-idea)
  - [10.2 Inputs and outputs](#102-inputs-and-outputs)
  - [10.3 Why predict redundant quantities?](#103-why-predict-redundant-quantities)
  - [10.4 Turning images into tokens](#104-turning-images-into-tokens)
  - [10.5 Alternating-Attention: the one architectural idea](#105-alternating-attention-the-one-architectural-idea)
  - [10.6 The prediction heads](#106-the-prediction-heads)
  - [10.7 Training losses](#107-training-losses)
  - [10.8 Fixing the scale: ground-truth normalization](#108-fixing-the-scale-ground-truth-normalization)
  - [10.9 Training recipe and data](#109-training-recipe-and-data)
  - [10.10 Results](#1010-results)
  - [10.11 Cost: runtime and memory](#1011-cost-runtime-and-memory)
  - [10.12 Limitations](#1012-limitations)
  - [10.13 Using VGGT on your video](#1013-using-vggt-on-your-video)
- [11. After VGGT: Where the Field Went](#11-after-vggt-where-the-field-went)
- [12. Choosing a Method](#12-choosing-a-method)
- [13. An End-to-End Recipe for the Original Problem](#13-an-end-to-end-recipe-for-the-original-problem)
- [14. Takeaways](#14-takeaways)
- [15. Sources](#15-sources)

---

## 1. Setup and Notation

These symbols recur throughout. Each is also explained the first time it appears in an equation.

| Symbol | Meaning |
| --- | --- |
| $W, H$ | Image width and height in pixels. |
| $(u, v)$ | Pixel coordinates: $u$ = column (grows to the right), $v$ = row (grows **downward**). |
| $(X, Y, Z)$ | A 3D point in the **camera's own frame**: $X$ right, $Y$ down, $Z$ forward (the "OpenCV convention"). $Z$ is the point's **depth**. |
| $f_x, f_y$ | Focal lengths **measured in pixels** (horizontal and vertical). Usually $f_x \approx f_y = f$. |
| $(c_x, c_y)$ | The **principal point**: the pixel the optical axis passes through, usually the image center $\approx (W/2, H/2)$. |
| $K$ | The $3 \times 3$ **intrinsics matrix** built from $f_x, f_y, c_x, c_y$. It describes the camera's "lens + sensor". |
| $\mathrm{FOV}_x$ | Horizontal field of view: the angle the image spans left-to-right. |
| $\mathbf{X}_w$ | A 3D point in the shared **world frame** (one coordinate system for the whole scene). |
| $R, \mathbf{t}$ | **Extrinsics** (the camera pose): rotation $R$ ($3\times3$) and translation $\mathbf{t}$ (3-vector) mapping world coordinates into camera coordinates. |
| $\mathbf{C}$ | The camera center in world coordinates. The sequence of $\mathbf{C}_i$ over frames is the **trajectory**. |
| $D(u,v)$ | A **depth map**: depth $Z$ for every pixel. |
| $P(u,v)$ | A **point map**: a full 3D point $(X,Y,Z)$ for every pixel, in some chosen frame. |
| $i, j$ | Frame index $i = 1, \dots, N$; 3D point index $j$. |

---

## 2. Camera Basics: How 3D Becomes 2D, and Back

Everything in this note rests on one model of how a camera turns the 3D world into a 2D image. Once you have that model, "projecting back" is just running it in reverse. Every 3D reconstruction method is a way of inverting it when parts of it are unknown.

### 2.1 The pinhole camera

Imagine a closed box with a tiny hole in one face and film on the opposite face. Light from a point in the world travels in a straight line through the hole and lands on the film. That is the **pinhole camera**, and real lenses behave almost exactly like it, apart from distortion, which we ignore here.

Place the hole at the origin and let the camera look along the $+Z$ axis. Put the image plane at distance $f$ in front of the hole: the real film is behind it, upside down, but a virtual plane in front is mathematically identical and avoids the flip.

![Left: a 3D point projects through the camera center to a pixel; similar triangles give y = fY/Z. Right: a pixel only defines a ray; the depth Z selects one point along it.](assets/pc_pinhole_projection.jpg)

*Left: projection. Right: back-projection. A pixel by itself only tells you the **direction** to the point; the depth tells you **how far** along that direction. Original diagram.*

The left panel shows two similar triangles. One is the image point at height $y$ on a plane at distance $f$. The other is the 3D point at height $Y$ and depth $Z$. Equal angles give

$$
\frac{y}{f} = \frac{Y}{Z} \quad\Longrightarrow\quad y = f\,\frac{Y}{Z}, \qquad \text{and likewise} \qquad x = f\,\frac{X}{Z}.
$$

**What this says:** the image position is the 3D position **divided by depth**. This single division is the root of everything that follows:

- **Far things look small.** Doubling $Z$ halves $x$ and $y$. That is perspective.
- **Depth is destroyed.** Every point on the line through the origin with the same ratio $X/Z$ and $Y/Z$ lands on the same pixel. The right panel shows this: a pixel defines a **ray**, not a point. Recovering 3D from 2D means recovering, for each pixel, *where on its ray* the surface was.
- **Scale is destroyed.** Multiply $X$, $Y$, $Z$ all by 2 and $x$, $y$ don't change. This is why a photo of a toy car can look like a real car. Keep it in mind; it comes back in [Section 4.3](#43-scale-consistent-but-still-not-metric).

### 2.2 The intrinsics matrix and the field of view

The formula above gives positions in the same units as $f$, measured from the optical axis. Real images index pixels from the **top-left corner**, so we add the principal point $(c_x, c_y)$. We also express $f$ in **pixels**, so that $u, v$ come out as pixel indices:

$$
u = f_x \frac{X}{Z} + c_x, \qquad v = f_y \frac{Y}{Z} + c_y .
$$

- $f_x$, $f_y$ are the focal length in pixel units. A larger focal length means a more "zoomed-in" image.
- $c_x$, $c_y$ shift the origin from the image center to the corner. For almost all cameras they are very close to $W/2$ and $H/2$.

It is convenient to write this as one matrix product. Stack the pixel as $[u, v, 1]^\top$, a so-called **homogeneous** coordinate with an extra 1 that lets a shift be written as a matrix multiply. Then

$$
Z \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \underbrace{\begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}}_{K} \begin{bmatrix} X \\ Y \\ Z \end{bmatrix}.
$$

Multiply out the right side and you get $(f_x X + c_x Z,\; f_y Y + c_y Z,\; Z)$. Dividing the first two entries by the third, $Z$, gives back exactly the two equations above. $K$ is the **intrinsics matrix**. It contains everything about the camera itself (lens and sensor) and nothing about where the camera is.

**Field of view and focal length are the same information.** The right edge of the image is $W/2$ pixels from the center. The ray through it makes an angle of $\mathrm{FOV}_x/2$ with the optical axis. So

$$
\tan\!\left(\frac{\mathrm{FOV}_x}{2}\right) = \frac{W/2}{f_x} \quad\Longrightarrow\quad f_x = \frac{W/2}{\tan(\mathrm{FOV}_x/2)} .
$$

Your proposed guess of a 90° FOV gives $\tan 45^\circ = 1$, so $f_x = W/2$. For a 640-pixel-wide image, $f_x = 320$ px.

**Is 90° a good guess?** Usually not. A typical phone main camera has a "26 mm equivalent" lens: the focal length that would give the same view on a 36 mm-wide film frame. Its horizontal FOV is about $2\arctan(18/26) \approx 69^\circ$. Ultra-wide phone lenses are around 100–120°. If the photo has EXIF metadata, you can read the 35 mm-equivalent focal length $f_{35}$ and compute $f_x \approx W \cdot f_{35} / 36$ directly. COLMAP, a standard reconstruction tool, defaults to $f = 1.2 \max(W, H)$ when it has nothing better, which is a fairly narrow ~45° FOV. [Section 3.3](#33-guessing-the-field-of-view-what-goes-wrong) shows what a wrong guess does to the geometry.

### 2.3 Back-projection: pixel plus depth gives a 3D point

Now run the camera backwards. Given a pixel $(u, v)$ and its depth $Z$, solve the two projection equations for $X$ and $Y$:

$$
X = \frac{(u - c_x)\, Z}{f_x}, \qquad Y = \frac{(v - c_y)\, Z}{f_y}, \qquad Z = Z .
$$

In matrix form, invert $K$:

$$
\begin{bmatrix} X \\ Y \\ Z \end{bmatrix} = Z \; K^{-1} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}.
$$

**Reading it:**
- $K^{-1}[u, v, 1]^\top$ is the **ray direction** through that pixel, scaled so its $Z$-component is 1.
- Multiplying by the depth $Z$ walks along the ray to the surface.

This is the "project it back" step from the problem statement. It is exact, as long as you know $K$ and the true $Z$.

### 2.4 Extrinsics: where the camera is

Back-projection gives points in the **camera's own** frame: "1 m to my right, 2 m ahead of me". With one image that's all you need. With a video the camera moves, so "ahead of me" means something different in every frame. We need a single **world frame** and, for each frame, the transformation between world and camera. That transformation is the **camera pose**, or **extrinsics**:

$$
\mathbf{X}_c = R\,\mathbf{X}_w + \mathbf{t}.
$$

- $\mathbf{X}_w$ is a point in world coordinates and $\mathbf{X}_c$ is the same point in camera coordinates.
- $R$ is a $3\times3$ rotation matrix (orthonormal, determinant 1) that rotates world axes into camera axes.
- $\mathbf{t}$ is a translation vector.

This is the "world-to-camera" convention used by OpenCV, COLMAP, and VGGT.

Two useful consequences:

- **Camera center.** The camera center is the world point that lands at the camera origin, $\mathbf{X}_c = \mathbf{0}$. Solving $R\mathbf{C} + \mathbf{t} = \mathbf{0}$ gives $\mathbf{C} = -R^\top \mathbf{t}$, using $R^{-1} = R^\top$ for rotations. The list $\mathbf{C}_1, \mathbf{C}_2, \dots$ over frames is the **camera trajectory**. The orientation in world coordinates is $R^\top$: its columns are the camera's right, down, and forward axes expressed in the world frame.
- **Camera to world.** Inverting the pose takes a camera-frame point to the world: $\mathbf{X}_w = R^\top(\mathbf{X}_c - \mathbf{t})$.

Combining back-projection with this inverse gives **the central equation of this note**: turning pixel $(u,v)$ of frame $i$, with depth $D_i(u,v)$, into a world point:

$$
\boxed{\;\mathbf{X}_w = R_i^\top\!\left( D_i(u,v)\; K_i^{-1}\begin{bmatrix} u \\ v \\ 1\end{bmatrix} - \mathbf{t}_i \right)\;}
$$

Read it right to left:
1. Make the pixel's ray: $K_i^{-1}[u,v,1]^\top$.
2. Walk along it by the depth: $D_i(u,v)$.
3. Undo the camera's pose: subtract $\mathbf{t}_i$, rotate by $R_i^\top$.

Every video method in this note is, in the end, a way of getting $K_i$, $R_i$, $\mathbf{t}_i$, and $D_i$ for every frame so this equation can be applied.

A pose has **6 degrees of freedom**: 3 for rotation and 3 for translation. Rotations can be stored as matrices, Euler angles, axis-angle, or **quaternions** (4 numbers). VGGT predicts quaternions; see [Euler Angles vs. Quaternions](euler_vs_quaternions.md) for why that is the usual choice for learning.

### 2.5 A worked example

Take a 640×480 image with an assumed 90° FOV, so $f_x = f_y = 320$ and $(c_x, c_y) = (320, 240)$. A pixel at $(u, v) = (480, 120)$ has predicted depth $Z = 2.0$ m.

$$
X = \frac{(480 - 320)\cdot 2.0}{320} = 1.0 \text{ m}, \qquad Y = \frac{(120 - 240)\cdot 2.0}{320} = -0.75 \text{ m}, \qquad Z = 2.0 \text{ m}.
$$

So the surface seen at that pixel is 1 m to the right, 0.75 m **up** (negative $Y$, because $Y$ points down), and 2 m ahead. Give it that pixel's RGB color and you have one colored 3D point. Do it for all 307,200 pixels and you have the whole cloud.

Now suppose this is frame $i$ of a video and the camera had moved 0.5 m to the right without rotating. Then $R_i = I$ and the camera center is $\mathbf{C}_i = (0.5, 0, 0)$. From $\mathbf{C} = -R^\top\mathbf{t}$ we get $\mathbf{t}_i = (-0.5, 0, 0)$. The boxed equation gives $\mathbf{X}_w = (1.0 + 0.5,\; -0.75,\; 2.0) = (1.5, -0.75, 2.0)$. The point is 1.5 m right of where the camera *started*, as expected.

### 2.6 Plücker coordinates for camera conditioning

Suppose you're giving a video model a **desired camera trajectory**. You could give it one pose matrix per frame. But the model has to produce an entire image: the top-left patch and the center patch look along different rays, even though they share the same camera pose. A **ray map** puts that geometry where the model needs it: alongside each image location. Plücker coordinates are one way to write down those rays. They're coordinates for **lines in 3D**, not a new coordinate system for points.

**Start with the same ray as in back-projection.** For pixel $(u,v)$, take the camera-frame ray $K^{-1}[u,v,1]^\top$ from [Section 2.3](#23-back-projection-pixel-plus-depth-gives-a-3d-point). Rotate it into the world with $R^\top$ and divide by its length. This gives the unit viewing direction $\mathbf{d}$:

$$
\mathbf{d} =
\frac{R^\top K^{-1}[u,v,1]^\top}{\big\lVert R^\top K^{-1}[u,v,1]^\top \big\rVert}.
$$

This says **which way** the pixel looks. It doesn't say **which line** it looks along: two cameras can look in the same direction from different positions. We know one point on this line, the camera center $\mathbf{C}=-R^\top\mathbf{t}$. Instead of storing that point, Plücker coordinates store the line's **moment** $\mathbf{m}$:

$$
\mathbf{m} = \mathbf{C} \times \mathbf{d},
\qquad \text{Plücker coordinates} = (\mathbf{m},\mathbf{d}).
$$

The cross product drops the part of $\mathbf{C}$ that lies along $\mathbf{d}$. If you choose a different point $\mathbf{C}+a\mathbf{d}$ on the same line, where $a$ is any signed distance along the line, the moment stays the same: the extra term is $a(\mathbf{d}\times\mathbf{d})=\mathbf{0}$. With a unit direction, the length of $\mathbf{m}$ is the line's shortest distance from the world origin. Its direction, together with $\mathbf{d}$, tells you which side the line is on. One pair describes the **oriented line**, not exactly where the camera starts on that line. In a pinhole camera, the full set of pixel lines still locates the camera center: that's where they meet.

**A concrete example.** Put the first camera at the world origin, looking forward along $+Z$. Its center pixel has $\mathbf{d}=(0,0,1)$ and $\mathbf{m}=\mathbf{0}$. Slide the camera 0.5 m right without turning: the center pixel still has $\mathbf{d}=(0,0,1)$, but its moment is now $(0,-0.5,0)$. Same direction, different line. Move straight forward instead and the *center pixel's* line doesn't change at all, but the off-center lines do. That's why you want the map, not just one ray.

**Why not just pass the pose matrices?** You can. [MotionCtrl](https://arxiv.org/html/2312.03641v2) feeds the per-frame rotation and translation to its temporal blocks. It's compact, but the network has to combine that global pose with the pixel location and intrinsics (whether supplied separately or assumed fixed) to work out where each pixel looks. [CameraCtrl](https://arxiv.org/html/2404.02101v1) does that conversion up front. It makes a six-channel ray map for each frame and encodes those maps into features the video model can use at corresponding spatial locations. A change in focal length shows up directly: off-center rays fan out for a wider lens, even if the pose matrix hasn't changed.

The benefit is **spatial alignment, not extra information**. A ray map is computed from $K$, $R$, and $\mathbf{t}$; it contains no depth or scene geometry. You could also give each pixel $(\mathbf{C},\mathbf{d})$: that has the same spatial alignment, but repeats the camera center and picks a specific starting point instead of describing the line itself. Plücker is a useful choice, not a requirement. Dense maps cost more to store than pose matrices, and their moments depend on the chosen world origin and translation units. Use one shared reference frame and scale for the clip, and use intrinsics that match the image grid after any crop or resize.

---

## 3. One Image to a Colored Point Cloud

### 3.1 The baseline pipeline, made precise

1. **Depth.** Run a monocular depth network on the image to get $D(u,v)$.
2. **Intrinsics.** Choose $K$: guess a FOV, read EXIF, or predict it (see 3.4).
3. **Back-project** every pixel with $\mathbf{X} = D(u,v)\,K^{-1}[u, v, 1]^\top$.
4. **Color** each point with the pixel's RGB.
5. **Clean up** (see 3.5) and save, e.g. as a `.ply` file.

![A synthetic image, its depth map, and the resulting colored point cloud viewed from the side, showing the spheres as front-facing shells.](assets/pc_unprojection_demo.jpg)

*A synthetic scene rendered with a 90° FOV, its exact depth map, and the back-projected colored cloud. Even with perfect depth the spheres are **shells**: only the front halves exist, because the camera never saw the backs. Original figure, rendered by a small ray caster in `scripts/make_pointcloud_figs.py`.*

In code, the whole thing is a few lines of numpy:

```python
import numpy as np, open3d as o3d

H, W = depth.shape                     # depth: (H, W) array in meters
f = (W / 2) / np.tan(np.radians(fov_deg) / 2)
cx, cy = W / 2, H / 2
v, u = np.mgrid[0:H, 0:W]              # pixel grid
X = (u - cx) * depth / f
Y = (v - cy) * depth / f
pts = np.stack([X, Y, depth], -1).reshape(-1, 3)
cols = rgb.reshape(-1, 3) / 255.0      # rgb: (H, W, 3) uint8

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(pts)
pcd.colors = o3d.utility.Vector3dVector(cols)
o3d.io.write_point_cloud("scene.ply", pcd)
```

The pipeline is right. The trouble is hidden in steps 1 and 2: **what exactly is the network's "depth"**, and **what is $f$**?

### 3.2 What a depth network actually outputs: relative vs. metric depth

Popular monocular depth models fall into two kinds, and mixing them up is the most common mistake in this pipeline.

**Relative ("affine-invariant") depth.** MiDaS and Depth Anything V1/V2 (the default checkpoints) are trained on a huge mix of datasets: laser scans, stereo movies, synthetic renders. These datasets **don't share a scale**. A stereo movie gives disparity with an unknown camera baseline, so you can't know whether a pixel is 2 m or 20 m away. To train on all of them, the loss deliberately ignores scale and offset. It aligns the prediction to the ground truth with the best scale and shift before measuring error. The network therefore learns only the *shape* of the depth, and it usually outputs **inverse depth**, or **disparity**, $\rho \propto 1/Z$:

$$
\hat\rho(u,v) \approx \frac{a}{Z(u,v)} + b, \qquad a > 0 \text{ and } b \text{ unknown, one pair per image.}
$$

**Why disparity and not depth?** Disparity is bounded: the sky has $\rho \approx 0$ instead of $Z = \infty$. It is also what stereo data naturally provides, and it spends more precision on nearby things, which are usually what matters.

**What goes wrong if you back-project it naively.** Suppose you take $Z' = 1/\hat\rho$ as depth. Then

$$
Z' = \frac{1}{a/Z + b} = \frac{Z}{a + bZ}.
$$

- If $b = 0$, then $Z' = Z/a$: the whole scene is uniformly scaled. That's harmless; it's just "in the wrong units".
- If $b \neq 0$, the denominator depends on $Z$. As $Z \to \infty$, $Z' \to 1/b$: everything far away gets **crushed onto a wall at finite depth**. Mathematically this is a projective warp. Planes stay planes but **tilt**, and angles and distances become wrong.
- If instead the model outputs depth with an unknown **shift** ($Z' = sZ + c$), flat surfaces **curve**.

![Left: depth used vs true depth for correct, scale-only, disparity-shift, and depth-shift errors. Right: a flat floor back-projected under each error: scale keeps it flat, disparity shift tilts it and crushes distance, depth shift curves it.](assets/pc_affine_depth_bending.jpg)

*A flat floor, seen from the side, back-projected under each error. A pure scale error keeps the shape right. Any shift error changes the **shape**: a disparity shift tilts and crushes it, a depth shift bends it. Original figure.*

**Takeaway:** with relative-depth models you must know or estimate **both** $a$ and $b$, not just a global scale, before the cloud is even shaped correctly. With one image and nothing else you can't.

**Metric depth models** are trained to output depth in meters directly. They learn the absolute size of the world from cues like "doors are about 2 m tall" and "cars are about 4.5 m long", which is a *learned prior*, not a measurement. Examples are Depth Pro, UniDepth, Metric3D v2, MoGe-2, and the metric fine-tunes of Depth Anything V2. Their output can be back-projected directly, *if* the focal length is right.

### 3.3 Guessing the field of view: what goes wrong

Even with perfect depth, a wrong $f$ distorts the cloud. Back-projecting with an assumed focal length $f'$ instead of the true $f$ gives

$$
X' = \frac{(u - c_x)\,Z}{f'} = X \cdot \frac{f}{f'}, \qquad Y' = Y\cdot\frac{f}{f'}, \qquad Z' = Z.
$$

The scene is **stretched sideways and vertically by $f/f'$ but not in depth**. This anisotropic stretch changes angles.

Assume 90° when the truth is 60° and $f/f' = \tan 45^\circ/\tan 30^\circ \approx 1.73$: the scene becomes 73% too wide for its depth. A right-angled room corner opens up to about 115°. Assume too narrow a FOV and the scene is squashed, so corners close up.

![Top-down view of a 90-degree room corner back-projected with the correct FOV, a too-wide guess, and a too-narrow guess; the apparent corner angle changes to 115 and 63 degrees.](assets/pc_fov_error.jpg)

*The same depth map back-projected with three assumed FOVs. Only the correct one keeps the right-angled corner at 90°. Original figure.*

**Can a network know the focal length from one picture?** Surprisingly often, yes. Perspective leaves fingerprints:

- Parallel lines (building edges, floor tiles) converge **faster** in a wide-angle image.
- Nearby objects look exaggerated with a wide lens and flattened with a telephoto.

Each focal length is consistent only with certain depth layouts. A network trained on many images with known intrinsics learns to read these cues. It is still a prior, not a measurement, and it fails on images with few perspective cues, such as a close-up of a wall.

### 3.4 Doing better: models that also predict the camera

The better single-image answer is to **predict depth and the camera together**, so neither the FOV nor the shift is a guess.

| Model | What it outputs | Key idea |
| --- | --- | --- |
| **Depth Pro** (Apple, 2024) | Metric depth + focal length | Fast (~0.3 s for a 2.25-MP image), sharp object boundaries; a separate head estimates FOV from the image. |
| **UniDepth / UniDepthV2** (2024–25) | Metric depth + camera | Predicts a per-pixel camera **ray map** (the direction each pixel looks) along with depth, so it works with unknown cameras. |
| **Metric3D v2** (2024) | Metric depth + surface normals | Maps every training image to a "canonical camera" to resolve the focal–depth ambiguity. Expects the focal length as input when you have it. |
| **MoGe** (2025) / **MoGe-2** (2025) | A full **point map** + recovered focal; MoGe-2 adds metric scale | Predicts $(X, Y, Z)$ per pixel directly, then solves for the focal length and shift that best explain it. Very accurate geometry. |

**Why predicting a point map is attractive (MoGe's insight).** A point map $P(u,v) = (X, Y, Z)$ expressed **in the camera's own frame** *contains* the camera. Since $u - c_x = f X/Z$ must hold at every pixel, a one-parameter least-squares fit over all pixels recovers $f$. The network never has to output a guessed number; it outputs geometry, and the camera falls out.

The three families of models use this idea differently:
- **MoGe**'s raw prediction is only *affine-invariant*: correct up to a global scale and an unknown **shift along the depth axis**. So MoGe solves jointly for the focal length *and* that $z$-shift (a small optimization) before the points are usable.
- **DUSt3R** recovers focal lengths from its point maps in this way ([Section 9.1](#91-the-point-map-idea)).
- **VGGT** instead predicts the field of view **explicitly** with a camera head ([Section 10.2](#102-inputs-and-outputs)).

**Recommended single-image recipe:** run MoGe-2 or Depth Pro, use *its* focal length and metric depth, back-project, clean up. You'll get a cloud with roughly correct shape and approximately metric scale, with no 90° guess.

### 3.5 Practical clean-up

Real depth maps produce artifacts that make raw clouds look bad:

- **Flying pixels.** At a depth discontinuity, such as a chair edge against a far wall, networks blur depth across the edge. The in-between pixels back-project to points floating in mid-air, forming streaks along the viewing rays. Fix: drop pixels where the depth gradient is large relative to the depth itself, e.g. $\lvert\nabla D\rvert / D$ above a threshold.
- **Sky and infinity.** Sky has no meaningful depth. Mask it with a sky segmenter, or drop points beyond a maximum distance.
- **Low-confidence regions.** Many models output a per-pixel confidence. Drop the lowest few percent, typically glass, mirrors, water, and thin structures.
- **Density.** Points near the camera are dense and far points are sparse, because one pixel covers more area far away. Voxel downsampling evens this out.

### 3.6 What one image fundamentally cannot give you

- **Hidden surfaces.** You only get what the camera saw: front-facing shells, with nothing behind objects. You can fill this in only with *generative* models that hallucinate plausible unseen content. Examples are multi-view diffusion models like CAT3D or ViewCrafter, which synthesize new views that are then reconstructed. That is imagination, not measurement.
- **Scale from geometry.** Absolute size comes only from learned priors. A dollhouse photographed well is ambiguous with a real house.
- **Verification.** Nothing in a single image lets you check the depth. If the network is wrong, nothing contradicts it.

A video fixes the last point and much of the first two.

---

## 4. What a Video Buys You

### 4.1 Coverage

The obvious benefit. As the camera moves, surfaces hidden in one frame appear in others: the back of the chair, the floor under the table. The final cloud is the union of everything seen, not one viewpoint's shell. [Figure in Section 9.1](#91-the-point-map-idea) shows a second view filling regions the first never saw.

### 4.2 Parallax: geometry from measurement instead of priors

The deeper benefit. When the camera moves sideways, **near points shift across the image more than far points**. That is **parallax**: hold a finger in front of your face and alternate eyes. The amount of shift is a direct geometric measurement of depth, with no learned prior.

The cleanest case is two cameras with the same orientation, separated sideways by a **baseline** $B$ (like your two eyes). A point at depth $Z$ appears at $u_1 = f X/Z + c_x$ in the first image and $u_2 = f (X - B)/Z + c_x$ in the second. The camera moved by $B$, so in its frame the point is $B$ further to the left. Subtracting gives the **disparity**:

$$
d = u_1 - u_2 = \frac{f B}{Z} \quad\Longrightarrow\quad Z = \frac{f B}{d}.
$$

Here $d$ is in pixels, $f$ in pixels, $B$ in meters. Measure how far a feature moved, and you know its depth. This is how stereo cameras and human vision work, and it is the core of all multi-view reconstruction.

**How accurate is it?** Matching is never perfect; say it's off by $\delta d$ pixels. Differentiating $Z = fB/d$ gives

$$
\delta Z \approx \frac{Z^2}{f B}\,\delta d .
$$

Two lessons:
- **Error grows with the square of depth.** Far things are much less certain.
- **Error shrinks with baseline.**

Numbers: with $f = 500$ px, $Z = 5$ m and 1 px of matching error, a 10 cm baseline gives $\delta Z \approx 0.5$ m (10%). A 1 m baseline gives 5 cm (1%). This is why video frames that are only milliseconds apart are nearly useless for triangulating against each other, and why methods pick **keyframes** far enough apart.

![Two cameras triangulating a point. With a wide baseline the uncertainty wedges overlap in a compact region; with a narrow baseline the overlap is a long sliver along the depth direction.](assets/pc_triangulation_parallax.jpg)

*Each camera's ray carries a small angular uncertainty (shaded wedge). Where the wedges overlap is where the point could be. Wide baselines pin depth down; narrow ones leave a long sliver of ambiguity along the viewing direction. Original diagram.*

### 4.3 Scale: consistent, but still not metric

This is the subtle question, so let's be precise.

**What a video gives you: one shared scale.** Run a monocular depth network on each frame separately and each frame comes out with its *own* scale (and shift). Frame 10 might put the table at 2 m, frame 11 at 2.3 m. Fuse them naively and you get double walls and ghosting. Multi-view geometry ties all frames together. Once a 3D point is triangulated, every frame that sees it must agree on where it is. So the entire reconstruction, every depth map and every camera position, lives in **one consistent unit**.

This holds as long as the frames form one **connected** reconstruction with enough parallax-rich overlap between them. If matching breaks somewhere (a blurry stretch, a featureless corridor), the reconstruction splits into separate pieces, and **each piece gets its own unrelated scale**.

**What it doesn't give you: meters.** Take the full projection of a world point into camera $i$, $\mathbf{X}_c = R_i\mathbf{X}_w + \mathbf{t}_i$, and scale the *whole world*: every point $\mathbf{X}_w \to s\mathbf{X}_w$ and every translation $\mathbf{t}_i \to s\,\mathbf{t}_i$. Then

$$
R_i (s\,\mathbf{X}_w) + s\,\mathbf{t}_i = s\,(R_i \mathbf{X}_w + \mathbf{t}_i) = s\,\mathbf{X}_c .
$$

Every camera-frame point is scaled by $s$, and pixels depend only on the ratios $X/Z$ and $Y/Z$, in which $s$ cancels. **Every pixel in every frame is identical.** The camera centers $\mathbf{C}_i = -R_i^\top \mathbf{t}_i$ scale by $s$ too. A small room filmed with a 1 m camera move gives exactly the same video as a room twice as big filmed with a 2 m move.

![A small scene with a small camera motion and a scaled-up scene with proportionally larger motion produce exactly the same image coordinates in both cameras.](assets/pc_scale_ambiguity.jpg)

*Left: two worlds, one 2.2× bigger with a 2.2× bigger camera move. Right: the pixel coordinates in both cameras are identical. No amount of video can distinguish them. Original figure.*

Rotating or translating the whole world doesn't change the images either. Together that is **7 unobservable degrees of freedom** (3 rotation, 3 translation, 1 scale). This is called the **gauge freedom**. Every method fixes it by convention, in two parts:
- **Fixing the first camera's pose** (e.g. "camera 1 is the origin, looking down $+Z$") removes the **6** rotation-and-translation freedoms.
- **Scale**, the 7th, needs its own convention, e.g. "the baseline between the first two cameras has length 1" or "the average scene depth is 1".

**How to get metric scale anyway.** You need one piece of outside information:

| Source | How it fixes scale |
| --- | --- |
| **Metric depth prior** | Compare a metric depth network's output to the reconstruction's depths **at the same pixels**, after the same resize/crop, using only valid, confident, static regions. The median ratio is the single global scale $s$. Cheap, but it is an **estimated** metric scale: only as good as the network's learned sense of size. |
| **IMU** (phones, drones, headsets) | An IMU measures acceleration (m/s²) and rotation rate. **Visual–inertial estimation** fits the trajectory and $s$ *jointly*, so the trajectory's acceleration matches the measurements; simply integrating the accelerometer twice drifts within seconds. It needs enough **changing** acceleration: at constant velocity the accelerometer only sees gravity, and scale stays unobservable. This is what ARKit and ARCore do. |
| **Stereo rig** | Two cameras with a known baseline $B$ in meters; $Z = fB/d$ is then metric. |
| **Known object** | A checkerboard, a door, or a car of known size in the scene. |
| **GPS / LiDAR** | External metric measurements. |

So the precise answer is: **a video resolves the *inconsistency* of scale across frames, but not the *absolute* scale**. Absolute scale needs one extra cue, and a metric depth model is the cheapest one.

**Scoring a camera trajectory: align first, then compare.** If you have a known camera path, don't compare its coordinates directly to the estimated ones. The same path could be drawn in a different coordinate system or in different units. First fit **one** rotation, translation, and scale for the whole estimated path using matching frames. Then measure how far apart the camera centers are and how much the camera orientations differ. That scale is supplied by the reference for scoring; the video did not recover it.

**A straight path is a trap for position-only alignment.** Imagine the camera centers are beads on a skewer. Twist the whole reconstruction around the skewer: the beads stay put, but the cameras turn with it. So even a perfect position match doesn't tell you how to align their orientations. One option is to use the first matched camera's full orientation to fix the twist, then score orientation errors on later frames. This is a limitation of the comparison, not evidence that the reconstruction failed.

### 4.4 Intrinsics from the video itself

With one image, the focal length is a guess or a learned prior. With many views it becomes a **measurement**. A wrong focal length makes rays from different frames fail to intersect consistently. Optimization methods such as bundle adjustment ([Section 5.6](#56-bundle-adjustment-the-joint-refinement)) treat $f$ as one more unknown and pick the value under which everything lines up. This is called **self-calibration**. It needs reasonable camera motion: pure forward motion or very little rotation leaves $f$ poorly determined. That 90° guess becomes unnecessary.

### 4.5 Many looks at each point

Each surface point is seen in many frames, which gives:

- **Denoising.** Average many noisy estimates of the same point.
- **Outlier rejection.** If a depth estimate in one frame disagrees with what five other frames say, drop it.
- **Better color.** Averaging across views removes sensor noise. Specular highlights, which move with the viewpoint, can be detected and suppressed.

### 4.6 The new unknown, and new failure modes

The price of a video is a new unknown: the **camera pose of every frame**. To place frame $i$'s points into the world (the boxed equation in [Section 2.4](#24-extrinsics-where-the-camera-is)) you need $R_i$ and $\mathbf{t}_i$. To know those, you need to know where 3D points are relative to the camera, which needs depth. Poses and structure depend on each other, and the methods in Sections 5–10 are all ways of solving for both jointly. "Structure from Motion" is literally the name of this problem.

Videos also bring problems a single image doesn't have:

- **Moving objects.** People and cars violate the assumption that the world is static. They corrupt pose estimation and leave "ghost trails" in a fused cloud.
- **Pure rotation.** A camera panning on a tripod has *no baseline* and so no parallax. You can recover the rotation but not depth.
- **Motion blur, rolling shutter** (the frame's rows are captured at slightly different times), **auto-exposure changes**.
- **Drift.** Long sequences accumulate small errors ([Section 7](#7-family-b-visual-slam-and-visual-odometry)).
- **Compute.** Thousands of frames.

### 4.7 Gravity alignment: which way is up?

**Does the first camera become the world frame?** It can. Choosing that frame means putting its center at the origin and using its right, down, and forward directions as the world axes. The cloud and all other camera poses are then expressed in those axes; the first camera's pose would be the identity in that frame. [VGGT](#102-inputs-and-outputs) learns this convention, although its predicted first pose need not be exactly identity. A classical SfM reconstruction such as [COLMAP](#61-incremental-sfm-on-a-video) can start from a well-matched pair elsewhere in the video, so don't assume its world frame is the first chronological frame. Either way, the reference is a choice, not a physical measurement.

Imagine filming a room with your phone tilted sideways in the opening frame. If that frame defines the axes, the reconstructed floor may look tilted in an axis-aligned viewer even if the room was reconstructed correctly. **Orthographic projection removes perspective; it doesn't level the room.** A useful top view needs an axis that points physically up, not an axis inherited from the first camera.

**How do we find up for a real video?**

- **If the recording has synchronized inertial data**, use the gravity direction estimated by the phone's fused sensors or visual-inertial tracker. Transform it into the camera's axes if the sensor and camera use different axes. A plain uploaded MP4 may not include those measurements, and a raw accelerometer reading during motion is not a clean gravity estimate.
- **If you only have RGB**, estimate up in several well-spaced frames. Doorframes and building edges give clues about which way is vertical; a visible sea horizon gives a clue about what is level. [GeoCalib](https://arxiv.org/abs/2409.06704) is one model that estimates gravity in camera coordinates from a single image. Use each pose's camera-to-world rotation $R_i^\top$ to express its up estimate in the shared frame, then combine the directions that agree. Averaging the estimates *before* rotating them would mix vectors expressed in different camera axes.
- **Cross-check against the cloud when a level floor is visible.** Fit a plane to points identified as floor and choose the normal that points into the room, not down into the ground. Don't simply choose the largest flat surface: it may be a wall, and a sloping path is not a level floor. If cues are missing or disagree, leave the reconstruction unlevelled and let the user set up manually.

**Rotate the whole reconstruction once.** Find one rotation that maps the estimated up vector to the new world's $+Z$. Apply it to every point, every camera center, and every camera's orientation together. This gives a level top view without changing what each camera saw, the scene's shape, or its scale. Gravity still leaves one free rotation: you can spin the room around its vertical axis without tilting it. For consistent-looking side views, you can choose the first camera's heading projected onto the horizontal plane as a display convention (use another frame if it looks nearly straight up or down). That defines a repeatable **front** for the clip, not necessarily the front of the room.

---

## 5. The Multi-View Geometry Toolkit

Before the four families of methods, here are the six building blocks they share. Classical methods use them explicitly. Learned methods like VGGT learn to do implicitly what these tools do. For a gentler first pass through SfM, see the [Structure from Motion and COLMAP section](gaussian-splatting.md#structure-from-motion-and-colmap) of the Gaussian splatting note.

### 5.1 Correspondences: the same point in two frames

Everything multi-view starts with **correspondences**: knowing that pixel $(u_1, v_1)$ in frame 1 and pixel $(u_2, v_2)$ in frame 2 are images of the *same* 3D point. Three common ways to get them:

- **Sparse features.** Detect distinctive spots, like corners and blobs, that can be re-found from another viewpoint. Describe each with a vector summarizing its local patch: the classic is **SIFT**, a 128-number histogram of gradient orientations; a learned one is **SuperPoint**. Then match descriptors across images, either by nearest neighbor with a "ratio test" that rejects ambiguous matches, or with a learned matcher like **LightGlue**, which reasons about all matches jointly.
- **Optical flow.** For consecutive video frames, estimate a dense 2D motion vector for every pixel (e.g. **RAFT**, a recurrent network). Dense, but only reliable between nearby frames.
- **Point tracking.** Follow chosen points through a whole video (e.g. **CoTracker**), including through brief occlusions. VGGT has a head that does this.

Matches are always partly wrong: repeated windows, textureless walls, moving objects. The next tool exists because of that.

### 5.2 RANSAC: fitting when many matches are wrong

**RANSAC** (RANdom SAmple Consensus) fits a model when a large fraction of the data are outliers:

1. Pick the **smallest** random subset of matches that determines the model. For relative camera motion that is 5 matches.
2. Fit the model to just that subset.
3. Count how many *other* matches agree with it within a small pixel tolerance. These are the **inliers**.
4. Repeat many times and keep the model with the most inliers, then refit it on all of them.

Why it works: if even 30% of matches are correct, a random 5-match sample is all-correct with probability $0.3^5 \approx 0.24\%$. A few thousand iterations almost surely hit one. A least-squares fit to all matches would instead be dragged away by the outliers. RANSAC wraps nearly every geometric estimation step in classical pipelines.

### 5.3 Epipolar geometry and the essential matrix

**The question:** given correspondences between two frames, what was the camera's motion $(R, \mathbf{t})$ between them?

**The geometric fact.** For a 3D point $\mathbf{X}$ seen by both cameras, three lines lie in **one plane**: the ray from camera 1 to $\mathbf{X}$, the ray from camera 2 to $\mathbf{X}$, and the **baseline** joining the two camera centers. This is the **epipolar plane**.

![Two cameras, a 3D point, the epipolar plane through both camera centers and the point, and the epipolar line in image 2 traced by all candidate depths along camera 1's ray.](assets/pc_epipolar_geometry.jpg)

*The epipolar plane (shaded) contains both camera centers and the 3D point. All candidate depths along camera 1's ray project to a single line in image 2, the **epipolar line**. So a match for a pixel in image 1 only needs to be searched along a line in image 2, not over the whole image. Original diagram.*

**Turning it into an equation.** Work in **normalized coordinates** $\hat{\mathbf{x}} = K^{-1}[u, v, 1]^\top$, the ray directions from [Section 2.3](#23-back-projection-pixel-plus-depth-gives-a-3d-point), so the intrinsics drop out. Then:

- Camera 1 sees the point at $\mathbf{X}_1 = Z_1 \hat{\mathbf{x}}_1$ in its frame, and camera 2 at $\mathbf{X}_2 = Z_2 \hat{\mathbf{x}}_2$.
- The relative pose maps one to the other: $\mathbf{X}_2 = R\mathbf{X}_1 + \mathbf{t}$.
- Take the cross product of both sides with $\mathbf{t}$. Since $\mathbf{t} \times \mathbf{t} = \mathbf{0}$, this gives $\mathbf{t} \times \mathbf{X}_2 = \mathbf{t} \times R\mathbf{X}_1$.
- Dot both sides with $\mathbf{X}_2$. The left side vanishes, because $\mathbf{t}\times\mathbf{X}_2$ is perpendicular to $\mathbf{X}_2$:

$$
0 = \mathbf{X}_2^\top (\mathbf{t} \times R\,\mathbf{X}_1) \quad\Longrightarrow\quad \hat{\mathbf{x}}_2^\top \underbrace{[\mathbf{t}]_\times R}_{E}\, \hat{\mathbf{x}}_1 = 0 .
$$

Here $[\mathbf{t}]_\times$ is the $3\times3$ matrix that performs "cross product with $\mathbf{t}$", and we divided out the nonzero depths $Z_1 Z_2$. The matrix $E = [\mathbf{t}]_\times R$ is the **essential matrix**.

**Why this is useful:**
- Each correspondence gives one linear equation in the entries of $E$, **without knowing any depths**.
- With 5 correspondences (Nistér's 5-point algorithm, inside RANSAC) or 8 (the simpler linear 8-point algorithm), you can solve for $E$.
- Then factor $E$ back into $R$ and $\mathbf{t}$. There are four candidate factorizations; keep the one that puts the points *in front* of both cameras.

If the intrinsics are unknown, the same derivation in pixel coordinates gives the **fundamental matrix** $F = K_2^{-\top} E K_1^{-1}$.

**Notice the scale ambiguity again.** The equation is unchanged if $\mathbf{t}$ is multiplied by any number, since $E$ is only defined up to scale. So two views give the rotation and the **direction** of translation, but not its length. $E$ has 5 degrees of freedom: 3 for rotation and 2 for the translation direction. This is [Section 4.3](#43-scale-consistent-but-still-not-metric) showing up in the algebra.

### 5.4 Triangulation

Once two camera poses are known, a correspondence gives two rays, and the 3D point is where they meet. Noise means they never quite meet, so we take the point that best explains both observations.

A common linear method, the **Direct Linear Transform (DLT)**, works like this:
- Each observation gives two linear equations in the unknown point, from "the projection of $\mathbf{X}$ equals the observed pixel".
- Stack them from all views that see the point.
- Solve the stacked system in the least-squares sense with an SVD.

As [Section 4.2](#42-parallax-geometry-from-measurement-instead-of-priors) showed, accuracy depends on the **triangulation angle** between the rays. Points seen only under a tiny angle are kept out or down-weighted.

### 5.5 PnP: locating a new camera against known 3D points

Once some 3D points exist, a **new** frame is placed by **Perspective-n-Point (PnP)**. Given $n$ known 3D points and the pixels where they appear in the new frame, find the camera pose that projects them there. Three points determine the pose up to a few discrete solutions (P3P), and a fourth disambiguates. Inside RANSAC this is fast and robust, and it is how classical pipelines "register" each new frame. Unlike the essential matrix, PnP gives a translation with the reconstruction's scale, because the 3D points already carry that scale.

### 5.6 Bundle adjustment: the joint refinement

Each step above introduces small errors, and errors in poses and points compound. **Bundle adjustment (BA)** fixes everything at once by solving one big least-squares problem over **all** camera parameters and **all** 3D points:

$$
\min_{\{K_i, R_i, \mathbf{t}_i\},\, \{\mathbf{X}_j\}} \;\sum_{(i,j)\,\in\,\text{observed}} \rho\!\left( \Big\lVert\, \mathbf{x}_{ij} - \pi\big(K_i (R_i \mathbf{X}_j + \mathbf{t}_i)\big) \Big\rVert^2 \right)
$$

Term by term:
- $\mathbf{x}_{ij}$ is the **observed** pixel of point $j$ in frame $i$, from feature matching.
- $R_i\mathbf{X}_j + \mathbf{t}_i$ moves the current 3D estimate into camera $i$'s frame, and $K_i$ applies the intrinsics.
- $\pi(\cdot)$ is the divide-by-depth step $\pi([a, b, c]) = (a/c,\, b/c)$, giving the **predicted** pixel.
- The difference between observed and predicted is the **reprojection error**, measured in pixels.
- $\rho$ is a **robust loss** such as Huber. It grows quadratically for small errors but only linearly for large ones, so a few bad matches that survived RANSAC can't dominate.

![Three cameras observing a 3D point estimate; on each image plane the observed pixel and the projection of the current estimate differ by a reprojection error arrow.](assets/pc_bundle_adjustment.jpg)

*Bundle adjustment moves every camera and every point a little, until the predicted projections (circles) land on the observed pixels (crosses) in all images at once. The "bundles" are the bundles of rays from each camera. Original diagram.*

**How it is solved.** The problem is non-linear, because of the rotation and the division in $\pi$, so it is solved iteratively. The usual method is **Levenberg–Marquardt**, a blend of Gauss–Newton and gradient descent. It needs a good starting point, which the earlier steps provide.

The problem is large but **sparse**. For example, 200 cameras × 6 pose parameters + 50,000 points × 3 coordinates is about 150,000 unknowns. But each residual involves just one camera and one point, and solvers like Ceres exploit this structure (via the "Schur complement" trick) to stay fast.

**What it gives you.** BA is where the **intrinsics get estimated** (self-calibration, [Section 4.4](#44-intrinsics-from-the-video-itself)) and where the final accuracy of classical methods comes from. BA does **not** fix the 7 gauge degrees of freedom; images can't, so they are pinned by convention. Holding the first camera's pose fixed removes 6. Scale is pinned separately, e.g. by fixing the distance between the first two cameras.

---

## 6. Family A: Classical Structure-from-Motion + Multi-View Stereo

![Four families of methods: classical SfM plus MVS, visual SLAM, depth prior plus poses, and feed-forward 3D models, each as a short pipeline of steps.](assets/pc_method_families.jpg)

*The four families covered in Sections 6–10. They differ in how much is optimized at test time versus learned beforehand. Original diagram.*

### 6.1 Incremental SfM on a video

**COLMAP** is the reference open-source SfM system. On a video it runs the toolkit above in a loop:

1. **Subsample frames.** Use, say, 2–5 frames per second so neighbors have enough baseline. Then extract features (SIFT, or SuperPoint) from each.
2. **Match.** For video, match each frame against its next few neighbors (**sequential matching**). Add **loop detection**: a quick image-retrieval search ("vocabulary tree") finds earlier frames of the same place, catching when the camera returns.
3. **Initialize.** Pick a well-separated, well-matched pair. Estimate $E$ with RANSAC, decompose it into $(R, \mathbf{t})$, and triangulate the first points. This pair defines the world frame and the arbitrary scale.
4. **Grow.** Repeatedly take the frame that sees the most existing 3D points, register it with PnP, triangulate the new points it sees, and run BA (local or global) to keep drift in check.
5. **Final global BA**, including intrinsics.

**Output:** a pose $(R_i, \mathbf{t}_i)$ and intrinsics $K_i$ for every registered frame (the **trajectory**), plus a **sparse** colored point cloud. "Sparse" means only the matched features, typically tens of thousands of points, not every pixel.

### 6.2 Global SfM

Incremental SfM adds one camera at a time, which is robust but slow for thousands of frames. **Global SfM** solves for all cameras at once:

1. From all pairwise relative poses, estimate every camera's absolute **rotation** together (**rotation averaging**).
2. Then solve for all **positions** and points jointly.
3. Finish with BA.

**GLOMAP** (2024) showed this can match COLMAP's accuracy while being one to two orders of magnitude faster.

### 6.3 Densifying: Multi-View Stereo and fusion

SfM gives camera poses and a sparse cloud. For a dense cloud, **Multi-View Stereo (MVS)** computes a depth for *every* pixel, **with the cameras now known and fixed**.

**The core idea is photo-consistency.** For a pixel in a reference frame, try many candidate depths along its ray. For each candidate, project the hypothesized 3D point into neighboring frames and compare the small image patches there. The right depth makes the patches look alike.
- **Plane-sweep** tries depths exhaustively.
- **PatchMatch stereo**, used by COLMAP, is much faster. It starts from random depth (and surface-orientation) guesses, propagates good guesses to neighboring pixels, and refines them randomly.

**Fusion.** Each frame's depth map is back-projected with the boxed equation from [Section 2.4](#24-extrinsics-where-the-camera-is). A point is kept only if several other views agree on its depth, which removes outliers. The survivors are merged into one dense colored cloud.

This is the classical, highest-fidelity answer to the problem in this note: **poses and intrinsics from SfM, dense colored points from MVS**.

### 6.4 Strengths and failure modes

**Strengths:**
- Precise: sub-pixel reprojection errors.
- Principled: everything is a measurement, with no learned priors that can hallucinate.
- Mature and free.

**Failure modes:**
- **Low texture.** White walls and sky give no features to match.
- **Repetitive structure.** Identical windows cause wrong matches.
- **Little parallax.** Pure rotation, or very slow motion.
- **Moving objects.**
- **Long runtime** on many frames.
- **Fragmentation.** Reconstructions split into disconnected pieces when matching fails across a gap.

These are exactly the cases where learned priors help, which motivates Families C and D.

---

## 7. Family B: Visual SLAM and Visual Odometry

**SLAM** stands for Simultaneous Localization And Mapping. It solves the same problem as SfM but **online**: frame by frame, as the video arrives, as a robot or AR headset must. **Visual odometry (VO)** is the same without the "remember and re-recognize places" part.

### 7.1 Tracking, mapping, loop closure

A SLAM system typically runs three loops:

- **Tracking (front end).** For each new frame, estimate its pose relative to the current map: PnP against map points, or direct image alignment. This must run at frame rate.
- **Local mapping (back end).** Every so often promote a frame to a **keyframe** (enough motion since the last one). Triangulate new points and run **local BA** over a sliding window of recent keyframes.
- **Loop closure.** Recognize when the camera returns to a previously mapped place, add a constraint saying "these two poses are related like *this*", and redistribute the accumulated error over the whole trajectory. This is done with **pose-graph optimization**: a cheaper cousin of BA that adjusts only poses.

**Why loop closure matters: drift.** Every frame-to-frame estimate has a tiny error. Chained over thousands of frames, those errors accumulate in position, heading, and (for monocular cameras) **scale**. Without loop closure, a walk around a block doesn't end where it started.

![A true closed-loop trajectory, a visual-odometry estimate that drifts and fails to close, and the corrected trajectory after loop closure.](assets/pc_slam_drift_loop.jpg)

*Simulated drift. Small per-frame heading and scale errors accumulate until the estimated end (red dot) is far from the start. Recognizing the revisited place gives one constraint (amber), and pose-graph optimization spreads the correction along the loop. Original figure.*

### 7.2 Feature-based, direct, and learned SLAM

- **Feature-based: ORB-SLAM3 (2021).** Tracks ORB features (fast binary corner descriptors) and runs the three loops above. Supports monocular, stereo, RGB-D, and camera+IMU. Very accurate when there is texture. Its map is sparse.
- **Direct: DSO (2016).** Skips features and descriptors. It directly minimizes the **photometric error**, the difference in pixel brightness between a pixel and where its 3D point reprojects in another frame, over poses and per-point depths. This uses all gradient-rich pixels, not just corners, so it works on weakly textured surfaces like edges on walls. But it is sensitive to brightness changes.
- **Learned: DROID-SLAM (2021).** The breakthrough in robustness:
  - It keeps a graph of frame pairs with overlapping views.
  - For each pair, a recurrent network (built on RAFT optical flow) predicts **dense flow corrections and per-pixel confidence weights**.
  - A **differentiable dense bundle adjustment layer** then updates all camera poses and a per-pixel **inverse depth** map for each keyframe, so the geometry agrees with the predicted flow.
  - Iterate.

  Because the BA layer is differentiable, the whole system is trained end to end, on the synthetic TartanAir dataset. It is far more robust than classical SLAM on hard footage, and it produces dense depth for every keyframe.
- **DPVO (2023)** is a faster, sparse-patch version of the same idea.
- **MASt3R-SLAM (2025)** builds real-time dense SLAM on top of MASt3R's two-view 3D predictions ([Section 9.2](#92-dust3r-and-mast3r-two-views-at-a-time)). It works without calibration, assuming only a generic camera.

**What SLAM gives you for this problem:** a trajectory (its main product) plus a sparse or dense map. For a dense colored cloud, back-project the dense keyframe depths (DROID-SLAM, MASt3R-SLAM), or feed the poses into Family C.

### 7.3 Adding an IMU for metric scale

**Visual-inertial odometry (VIO)** fuses the camera with an IMU, the accelerometer and gyroscope found in every phone:
- The gyroscope measures rotation rate, which stabilizes orientation during fast motion and blur.
- The accelerometer measures acceleration in m/s², which makes **metric scale observable** ([Section 4.3](#43-scale-consistent-but-still-not-metric)) when it is estimated **jointly** with the visual trajectory and the motion has enough varying acceleration. At constant velocity, scale stays ambiguous. It also makes the direction of gravity known.

ARKit and ARCore are VIO systems. If your video comes with IMU data, this is the most reliable route to a metric trajectory.

---

## 8. Family C: Monocular Depth Priors + Poses

This is your original idea, made multi-view: **depth network per frame, then back-project**. The missing ingredients were **poses** for each frame and a way to make every frame's depth **agree on one scale**. Families A and B provide both. The depth network contributes what geometry is bad at: dense depth everywhere, including on textureless walls.

### 8.1 The algorithm, step by step

1. **Poses.** Run SfM or SLAM (Family A or B) to get $K$, the per-frame $(R_i, \mathbf{t}_i)$, and a sparse set of triangulated 3D points $\mathbf{X}_j$ with the frames that see them.
2. **Depth.** Run a monocular depth network on every frame to get $D^{\mathrm{mono}}_i$. Use a video-consistent model such as Video Depth Anything if available, to reduce flicker.
3. **Align.** For each frame, solve for the scale (and shift) that maps $D^{\mathrm{mono}}_i$ onto the reconstruction's units, using the sparse points as anchors (8.2).
4. **Back-project** every pixel of every frame into the world with the boxed equation, using the aligned depth.
5. **Fuse** the overlapping per-frame clouds into one clean cloud (8.3), averaging colors.

### 8.2 Aligning each depth map to the shared scale

For frame $i$, take the sparse points $\mathbf{X}_j$ that frame $i$ sees:
- Their pixel is $\mathbf{x}_{ij}$.
- Their depth in the reconstruction is the third coordinate of $R_i\mathbf{X}_j + \mathbf{t}_i$; call it $z_{ij}$.
- The network's value at that pixel is $m_{ij} = D^{\mathrm{mono}}_i(\mathbf{x}_{ij})$.

Find the scale $s_i$ and shift $b_i$ that best map one to the other:

$$
\min_{s_i,\, b_i} \;\sum_{j \,\text{seen in}\, i} \big( s_i\, m_{ij} + b_i - z_{ij} \big)^2 .
$$

This is ordinary linear least squares with two unknowns, solved in closed form by a $2\times2$ system of normal equations. A few practical points:
- **Match the model's output type.** If the model outputs disparity, do the fit in disparity space, $1/z_{ij} \approx s_i m_{ij} + b_i$, for the reason in [Section 3.2](#32-what-a-depth-network-actually-outputs-relative-vs-metric-depth).
- **Fit robustly.** Use RANSAC or a median-based fit, because a few sparse points are always wrong.
- **Metric models need less.** If the model is metric, a scale-only fit is often enough.

![Left: scatter of monocular depth versus SfM depth for one frame with a least-squares fit line. Right: the implied scale of raw per-frame monocular depth fluctuates over frames, while aligned depth stays constant.](assets/pc_depth_alignment.jpg)

*Left: within one frame, monocular depth and SfM depth are related by a scale and shift, which a two-parameter fit recovers. Right: the raw per-frame scale wanders from frame to frame, which would produce ghosted, doubled surfaces if fused naively. After alignment, every frame shares the reconstruction's single scale. Original figure (simulated data).*

**Making it metric in the same step.** If the depth network is metric, compare its raw depths to the SfM depths across all frames. The median of $m_{ij}/z_{ij}$, taken over valid, confident, static points, is the global factor that converts the whole reconstruction, trajectory included, into **estimated** meters ([Section 4.3](#43-scale-consistent-but-still-not-metric)).

### 8.3 Fusing many depth maps into one cloud

Back-projecting 300 frames × 300,000 pixels gives 90 million points, mostly duplicates of the same surfaces with slightly different noise. Three standard fixes, in order of sophistication:

- **Voxel downsampling.** Divide space into small cubes (e.g. 1 cm). Replace all points in a cube with their average position and average color. Simple, fast, and it evens out density.
- **Multi-view consistency filtering.** Keep a pixel's point only if, projected into a few neighboring frames, its depth agrees with their depth maps within a tolerance. This removes flying pixels and moving objects that appear in only one frame.
- **TSDF fusion.** The standard for clean surfaces. It stores, in a voxel grid, a **truncated signed distance function**: for each voxel, roughly "how far in front of (+) or behind (−) the nearest surface am I", clipped to a small band around the surface. For each frame:
  - project every voxel into the image;
  - compare its depth to the depth map there;
  - update a **running weighted average** of this signed distance (and of color).

  The surface is where the averaged value crosses zero. You can extract it as a mesh with marching cubes, or as points. Because every voxel averages over many frames, noise cancels and holes fill. Open3D implements this in a few lines.

### 8.4 Consistent video depth and MegaSaM

Plain alignment treats the depth network as fixed. Stronger methods make depth and poses consistent jointly:

- **Consistent Video Depth (CVD, 2020)** fine-tunes the depth network *on the specific video at test time*, using COLMAP poses. A loss demands that depths agree across frames: a pixel's 3D point, reprojected into another frame, should land on the matching pixel at the matching depth. **Robust CVD (2021)** removes the dependence on COLMAP and optimizes poses and flexible depth corrections together.
- **MegaSaM (2025)** is the current reference for **casual, dynamic videos**: handheld phone footage with people moving and often little parallax.
  - It builds on DROID-SLAM's differentiable bundle adjustment ([Section 7.2](#72-feature-based-direct-and-learned-slam)).
  - It injects monocular depth priors (from Depth Anything and UniDepth) to initialize and regularize depth where parallax is weak.
  - It predicts **motion probability maps** so moving pixels are down-weighted during camera estimation.
  - It also estimates the focal length, then runs a consistent-video-depth optimization for final dense depths.

  It is a good default when the footage is messy.

### 8.5 Moving objects

Back-projection assumes a static world. A person walking across the scene appears at a different place in every frame, leaving a ghostly smear in the fused cloud. Even worse, if the person covers much of the image, their motion gets mistaken for camera motion. Options:

- **Mask** dynamic objects with a segmentation model (people, cars, animals), or with motion masks such as MegaSaM's. Exclude those pixels from both pose estimation and fusion.
- **Reconstruct in 4D**: keep one cloud per frame for the moving parts. MonST3R ([Section 9.3](#93-from-pairs-to-many-views)) and CUT3R do this.

---

## 9. Family D: Feed-Forward 3D Foundation Models

Families A–C are **optimization at test time**: match, solve, refine. Family D asks a bolder question. Can a large network, trained on enough 3D data, just **output** the cameras and the geometry from the images in a single forward pass, the way an image classifier outputs a label?

### 9.1 The point-map idea

The key representation, introduced by DUSt3R, is the **point map**. For each pixel of each image, the network predicts a full 3D point $P(u,v) = (X, Y, Z)$, expressed **in one shared reference frame**: the frame of camera 1, for all images.

![Two images of a scene and their point maps plotted together in camera-1 coordinates; overlapping regions coincide and image 2 adds regions image 1 never saw.](assets/pc_pointmap_two_views.jpg)

*Each image's point map lives in camera 1's frame. Where the views overlap, both clouds land on the same surfaces; where they don't, the second view extends the reconstruction. Original figure, rendered from a synthetic scene.*

Compare this to a depth map. A depth map is "how far along *my own* ray", which is useless for combining views without knowing the pose. A point map is "where in the *shared* world", so:

- **The fused cloud is just the union** of all point maps. No pose needed to combine them.
- **The cameras fall out.** Camera 1's focal length comes from the fit in [Section 3.4](#34-doing-better-models-that-also-predict-the-camera). Camera 2's pose comes from PnP between image 2's pixels and their predicted 3D points ([Section 5.5](#55-pnp-locating-a-new-camera-against-known-3d-points)).
- **No calibration is required on input.** The network never needs $K$ or poses.

### 9.2 DUSt3R and MASt3R: two views at a time

**DUSt3R (CVPR 2024)** takes exactly **two** images:
1. A shared Vision Transformer (ViT) encodes each image into patch tokens.
2. Two transformer decoders, one per image, exchange information via **cross-attention**: each image's tokens look at the other's. This is where the network effectively "matches" and "triangulates".
3. Heads output each image's point map in camera 1's frame, plus a per-pixel **confidence**.

Training uses a confidence-weighted 3D regression loss on scale-normalized ground truth.

For **more than two images**, DUSt3R runs the network on many **pairs** and then performs **global alignment**. This optimization solves for one point map per image in a common world frame, plus a rigid transform and scale per pair, so that all pairwise predictions agree. It is slow and memory-hungry: the VGGT paper notes DUSt3R runs out of memory beyond about 32 frames.

**MASt3R (ECCV 2024)** adds a head that outputs dense local **descriptors** for precise pixel matching, and trains on metric-scale data. Its matches feed a sparse global alignment (MASt3R-SfM) or the real-time MASt3R-SLAM ([Section 7.2](#72-feature-based-direct-and-learned-slam)).

### 9.3 From pairs to many views

The obvious next step was to process **all frames together**:

- **Spann3R (2024)** processes frames one at a time with a **spatial memory** of what has been reconstructed so far.
- **CUT3R (2025)** keeps a continuously updated recurrent **state**, so it can run online on streaming video. It also handles moving objects by predicting per-frame geometry.
- **MonST3R (2025)** fine-tunes DUSt3R on dynamic scenes to output per-timestep geometry for videos with motion.
- **Fast3R (2025)** puts all images into one transformer with all-to-all attention: over 1,000 images in a single pass.

**VGGT** (next section) is the model that made this direction clearly win. Fed forward alone, it outperformed optimization-based methods that take 10–50× longer.

---

## 10. VGGT in Depth

**VGGT: Visual Geometry Grounded Transformer.** Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea Vedaldi, Christian Rupprecht, David Novotny (Oxford Visual Geometry Group + Meta AI). **CVPR 2025 Best Paper.**

### 10.1 The big idea

Take a **large, fairly standard transformer**, with almost no 3D-specific design. Feed it **all** the images of a scene at once: one, a few, or hundreds. Train it on many 3D-annotated datasets to directly output **everything**:

- camera intrinsics and extrinsics,
- depth maps,
- point maps,
- point tracks,

for every frame. **No pairwise processing, no global alignment, no mandatory bundle adjustment.** On one H100 GPU it reconstructs 10 images in about 0.2 s, and it beats methods that take 10+ seconds of optimization.

This mirrors what happened in NLP and 2D vision. A general architecture plus scale plus data beat hand-engineered pipelines. The only 3D-flavored design choice is **alternating between per-frame and cross-frame attention** (10.5).

![VGGT architecture: frames are patchified by DINOv2, each frame gets a camera token and four register tokens, an alternating-attention transformer with 24 frame/global pairs processes all tokens, a camera head predicts quaternion, translation, and field of view, and a DPT head predicts depth, point maps, and tracking features feeding a tracking head.](assets/pc_vggt_architecture.jpg)

*The full model. Colors match the paper's terminology: camera token (red/amber), register tokens (gray), image patch tokens (blue). Original diagram based on Figure 2 of the paper.*

### 10.2 Inputs and outputs

The input is $N$ RGB images $I_1, \dots, I_N$ of the same scene, each $3\times H\times W$. They do not need to be a video or in any order. VGGT is a function

$$
f\big( I_1, \dots, I_N \big) = \big( \mathbf{g}_i,\; D_i,\; P_i,\; T_i \big)_{i=1}^{N}
$$

that returns, **per frame** $i$:

- **$\mathbf{g}_i \in \mathbb{R}^9$, the camera.** It concatenates:
  - a rotation quaternion $\mathbf{q}_i \in \mathbb{R}^4$,
  - a translation $\mathbf{t}_i \in \mathbb{R}^3$,
  - two field-of-view angles $\mathbf{f}_i \in \mathbb{R}^2$ (vertical and horizontal).

  The principal point is assumed to be the image center, which is true for almost all uncropped images. The focal lengths follow from [Section 2.2](#22-the-intrinsics-matrix-and-the-field-of-view): $f_y = (H/2)/\tan(\mathrm{FOV}_y/2)$ and $f_x = (W/2)/\tan(\mathrm{FOV}_x/2)$.
  - *Why a quaternion?* It is a smooth, compact rotation representation without the gimbal-lock problems of Euler angles; see [Euler vs. Quaternions](euler_vs_quaternions.md).
  - *Why FOV instead of focal length in pixels?* An angle doesn't change when you resize the image and stays in a small range, which is easier for a network to regress. (This is our intuition; the paper simply adopts the parametrization from VGGSfM.)
- **$D_i \in \mathbb{R}^{H\times W}$, the depth map** of frame $i$ in its own camera frame, plus a per-pixel confidence.
- **$P_i \in \mathbb{R}^{3\times H\times W}$, the point map**: each pixel's 3D point in the frame of **camera 1**, plus a per-pixel confidence. Point maps are "viewpoint-invariant": all frames' points live in the same coordinates.
- **$T_i \in \mathbb{R}^{C\times H\times W}$, tracking features**: a $C$-dimensional descriptor per pixel, which the tracking head uses to follow points across frames.

**The reference frame.** The world frame *is* camera 1, and every other camera is expressed relative to it.
- **In training,** camera 1's ground-truth pose is therefore the identity: quaternion $\mathbf{q}_1 = [0, 0, 0, 1]$ and $\mathbf{t}_1 = \mathbf{0}$.
- **At test time,** the camera head still **predicts** camera 1's pose like any other; nothing in the released code overwrites it with the identity. Its output is learned to be close to identity, not guaranteed to equal it.
- **Which outputs use this frame:** **point maps and camera poses** live in camera 1's frame. **Depth maps stay local** to each camera, since depth is always measured along that camera's own optical axis.

Using camera 1 as the frame targets the rotation-and-translation part (6 DoF) of the 7-DoF gauge from [Section 4.3](#43-scale-consistent-but-still-not-metric). The scale part is fixed by normalization (10.8), and that one normalization is shared by depths, point maps, and translations.

**Order invariance.** Apart from frame 1 being special, the network is **permutation-equivariant**: shuffle frames 2..N and the outputs shuffle the same way. There is no frame-index or timestamp embedding. So VGGT works on unordered photo collections as well as videos.

### 10.3 Why predict redundant quantities?

The outputs are **over-complete**. Given the depth $D_i$ and the camera $\mathbf{g}_i$, the point map is fully determined by the boxed equation from [Section 2.4](#24-extrinsics-where-the-camera-is):

$$
P_i(u,v) = R_i^\top\!\left( D_i(u,v)\, K_i^{-1} [u, v, 1]^\top - \mathbf{t}_i \right).
$$

Conversely, cameras can be recovered from point maps by PnP. So why predict all of them?

- **Training: multi-task supervision helps.** Asking one shared backbone to predict related quantities forces its features to encode the geometry consistently. The ablation (point-map accuracy on ETH3D, Chamfer distance, lower is better) drops noticeably when any task is removed:

  | Trained with | Overall error |
  | --- | --- |
  | all tasks (camera + depth + point map + tracks) | **0.709** |
  | without the camera loss | 0.834 |
  | without the depth loss | 0.727 |
  | without the tracking loss | 0.790 |

  Camera prediction helps the most. This is the "Chamfer distance" from [ICP and Chamfer Distance](misc/3D.md#chamfer-distance): the average nearest-neighbor distance between predicted and true point clouds, in both directions.
- **Inference: depth + camera beats the point-map head.** At test time, building the cloud by back-projecting the predicted **depth with the predicted cameras** is *more* accurate than the dedicated point-map head: ETH3D overall error 0.677 vs. 0.709. The authors attribute this to decomposition. Predicting "how far along this ray" plus "where is the camera" are two simpler problems than predicting "where in the world" directly. **This is the recommended way to build the point cloud** (10.13).

### 10.4 Turning images into tokens

A transformer processes a set of vectors called **tokens**. VGGT builds them in three steps.

1. **Patchify with DINO.** Each image is resized so its longer side is 518 pixels, then cut into $14\times14$-pixel patches. Each patch is encoded into a vector by a pretrained **DINOv2** backbone (a self-supervised ViT whose features are known to capture geometry and correspondence well). A 518×518 image gives $37\times37 = 1{,}369$ patch tokens; a 518×336 image gives $37\times24 = 888$. Call this number $K$ (not to be confused with the intrinsics matrix).
2. **Add one camera token per frame.** A learnable vector appended to each frame's tokens. It has no image content of its own. Through attention it collects information about that frame's viewpoint, and at the end it is decoded into $\mathbf{g}_i$. This is the same trick as the "[CLS]" token in BERT/ViT, which gathers a whole-input summary for classification.
3. **Add four register tokens per frame.** Also learnable, also content-free, and **discarded** at the output. *Why?* *Vision Transformers Need Registers* (Darcet et al., 2023) found that large ViTs "hijack" some background patch tokens as scratch memory for global information. Those tokens get abnormally large norms and corrupt dense outputs. Giving the network dedicated scratch tokens removes the artifacts. For a model whose whole job is dense per-pixel prediction, that matters.

**Telling frame 1 apart.** Frame 1 gets its **own** learnable camera and register tokens; frames 2..N all share a second set. This is the *only* way the network knows which frame is the reference. It's an elegant way to break symmetry without any frame-index embedding, which keeps the model order-independent for the other frames.

### 10.5 Alternating-Attention: the one architectural idea

**Self-attention in one paragraph.** Every token produces a *query* ("what am I looking for?"), a *key* ("what do I contain?"), and a *value* ("what do I pass on?"). Each token compares its query with the keys of the tokens it's **allowed** to see. It turns the similarities into weights with a softmax, then takes the weighted average of their values as its update. So "allowed to see" defines what information can flow. See [Attention](training_llms/005_Attention.md) for the full mechanics.

VGGT stacks two kinds of self-attention layers and alternates them:

- **Frame-wise attention.** Each token attends only to tokens **in its own frame**, including that frame's camera and register tokens.
- **Global attention.** Each token attends to **all tokens of all frames**.

One "layer" of VGGT is one frame-wise block followed by one global block, and there are $L = 24$ such layers: 48 attention blocks in total, about 1.2 B parameters. There is no cross-attention anywhere, only self-attention with different masks.

![Attention masks for 3 frames with 4 tokens each: frame-wise attention is block-diagonal, global attention is fully dense.](assets/pc_vggt_attention_masks.jpg)

*Which tokens may attend to which, for a toy case of $N = 3$ frames and 4 tokens per frame. Frame-wise attention is block-diagonal; global attention is dense. Original figure.*

**Why alternate?** Intuitively:

- **Global layers are where multi-view reasoning happens.** A patch in frame 5 can find the patch showing the same surface in frame 12 and compare where it appears. That is the learned equivalent of correspondence ([Section 5.1](#51-correspondences-the-same-point-in-two-frames)) and triangulation ([Section 5.4](#54-triangulation)).
- **Frame-wise layers keep each image coherent.** They let each frame's tokens consolidate per-image structure, such as the layout of its depth map, and let the camera token gather "what *this* frame sees". The paper says they "normalize the activations for the tokens within each image". Without them, every token is constantly mixed with thousands of tokens from other frames, and per-frame identity can wash out.

The ablation confirms the design. Same parameter count in every variant; point-map Chamfer error on ETH3D, lower is better:

| Backbone variant | Overall error |
| --- | --- |
| Cross-attention (each frame attends to all other frames, DUSt3R-style) | 1.061 |
| Global self-attention only | 0.827 |
| **Alternating frame-wise / global (VGGT)** | **0.709** |

**The cost picture.** Attention cost grows with the square of the number of tokens involved. With $N$ frames of $K$ tokens each:
- a **global** layer costs about $(NK)^2$;
- a **frame-wise** layer costs about $N K^2$, which is linear in $N$.

So frame-wise layers are nearly free; the global layers dominate. To see how large this gets: $N = 100$ frames at $K \approx 900$ tokens is about 90,000 tokens. A global layer then compares roughly $8 \times 10^9$ token pairs per head. That is only practical because FlashAttention never stores the full attention matrix; see [GPUs, TPUs, and FlashAttention](gpu-tpu-matmul-flashattention.md).

### 10.6 The prediction heads

**Camera head.** Takes the output camera tokens, one per frame, through **four more self-attention layers and a linear layer** to produce the 9 numbers $\mathbf{g}_i$. The released code refines this estimate over 4 iterations by default, each predicting a correction to the previous one, and returns the list of iterates; the last is used.

**DPT head, for all dense outputs.** The transformer outputs one token per $14\times14$ patch, but we need a value per **pixel**. **DPT** (Dense Prediction Transformer, Ranftl et al., 2021) is the standard decoder for this:
1. Take tokens from several transformer depths (early layers carry fine detail, late layers carry global context).
2. Reshape each back into a 2D grid ($37\times37$ for a square image).
3. Resample them to different resolutions.
4. Fuse them coarse-to-fine with convolutional upsampling blocks, giving a full-resolution feature map $F_i$.

From $F_i$:
- a $3\times3$ convolution outputs the **depth map** $D_i$ and the **point map** $P_i$;
- each comes with a positive **confidence** map, $\Sigma^D_i$ and $\Sigma^P_i$ (10.7);
- the same head also outputs the **tracking features** $T_i$.

**Tracking head.** Uses the **CoTracker2** architecture:
1. Given a query point $\mathbf{y}$ in some image, sample that image's feature map $T_q$ at $\mathbf{y}$.
2. **Correlate** this feature with every other frame's feature map to get "where does this look similar?" heat maps.
3. Self-attention layers turn these into precise 2D positions $\hat{\mathbf{y}}_i$ in every frame, plus a visibility score.

It assumes no temporal order, so it works on any image set. These tracks are exactly the correspondences bundle adjustment needs (10.10).

### 10.7 Training losses

VGGT is trained end to end with a sum of four losses:

$$
\mathcal{L} = \mathcal{L}_{\mathrm{camera}} + \mathcal{L}_{\mathrm{depth}} + \mathcal{L}_{\mathrm{pmap}} + \lambda\, \mathcal{L}_{\mathrm{track}}, \qquad \lambda = 0.05 .
$$

The first three turned out to have similar magnitudes and need no weighting; the tracking loss is down-weighted.

**Camera loss.** A Huber loss between predicted and true 9-vectors:

$$
\mathcal{L}_{\mathrm{camera}} = \sum_{i=1}^{N} \big\lVert \hat{\mathbf{g}}_i - \mathbf{g}_i \big\rVert_\epsilon .
$$

The Huber loss $\lVert\cdot\rVert_\epsilon$ is quadratic for errors smaller than $\epsilon$ and linear beyond. It behaves like MSE near the answer but doesn't explode on the occasional badly wrong label. That matters, because many ground-truth cameras themselves come from SfM and contain errors.

**Depth loss, with learned confidence ("aleatoric uncertainty").**

$$
\mathcal{L}_{\mathrm{depth}} = \sum_{i=1}^{N} \sum_{p} \Big[\, \Sigma^D_i(p)\, \big\lvert \hat D_i(p) - D_i(p) \big\rvert \;+\; \Sigma^D_i(p)\, \big\lVert \nabla \hat D_i(p) - \nabla D_i(p) \big\rVert \;-\; \alpha \log \Sigma^D_i(p) \,\Big] .
$$

Here $i$ runs over frames and $p$ over the pixels of each frame. (The paper writes the same thing compactly as norms of whole maps; we spell out the per-pixel sum so every term is a number.)

Term by term:
- $\hat D_i(p)$ is the predicted depth at pixel $p$ and $D_i(p)$ the ground truth.
- $\Sigma^D_i(p) > 0$ is the network's own per-pixel **confidence** (large = "I'm sure about this pixel").
- $\alpha$ is a fixed hyperparameter that sets the **weight of the confidence regularizer** (the third term).
- **First term:** depth error, weighted by confidence.
- **Second term:** error in the depth **gradients** $\nabla$, the differences between neighboring pixels. This rewards correct local *shape*, such as slopes, edges, and sharp boundaries, not just correct values. It is borrowed from monocular depth estimation, and DUSt3R lacked it.
- **Third term:** $-\alpha\log\Sigma^D_i(p)$ stops the network from cheating. Without it, setting confidence to zero everywhere would make the loss zero.

**Why this produces meaningful confidence.** Look at one pixel with expected error $e$ and confidence $c$. Its loss is $c\,e - \alpha\log c$. Setting the derivative to zero gives $e - \alpha/c = 0$, so the best confidence is $c^\ast = \alpha / e$: **confidence inversely proportional to the error the model expects there**. The network therefore learns to be unconfident about sky, glass, reflections, thin structures, and far-away pixels. During training it also automatically **down-weights** hard or noisily labeled pixels instead of letting them dominate. ("Aleatoric" means uncertainty that comes from the data itself, as opposed to the model's ignorance.) At test time these confidence maps are what you threshold to clean the point cloud.

**Point-map loss.** Identical in form, with $\hat P_i(p)$, $P_i(p)$ (now 3D vectors, so the absolute value becomes a vector norm), and the point-map confidence $\Sigma^P_i(p)$.

**Tracking loss.** Distance between predicted and true 2D track positions, summed over query points $j$ and frames $i$:

$$
\mathcal{L}_{\mathrm{track}} = \sum_{j}\sum_{i=1}^{N} \big\lVert \mathbf{y}_{j,i} - \hat{\mathbf{y}}_{j,i} \big\rVert ,
$$

plus a binary cross-entropy loss on whether each point is visible in each frame.

### 10.8 Fixing the scale: ground-truth normalization

This is where [Section 4.3](#43-scale-consistent-but-still-not-metric) meets training. Images don't determine the scene's scale or its global position, so many ground-truth answers are equally "correct" for the same images. A network can't be asked to predict an arbitrary choice. So every training example is put into a **canonical form**:

1. Express ground-truth **camera poses and point maps** in camera 1's coordinate frame. **Depth maps stay per-camera**: depth is always measured along each camera's own axis, so a change of world frame doesn't affect it.
2. Compute the **average distance from the origin of all 3D points** in the point maps.
3. Divide all translations, depth maps, and point maps by that number, so all three share **one** scale.

Unlike DUSt3R, VGGT does **not** normalize its *predictions* afterwards. The network must learn to output this canonical scale directly.

**Practical consequence:** VGGT's outputs are in **normalized units, not meters**. Typically "the scene's average distance from camera 1 is about 1". For metric results you need one of the scale sources from [Section 4.3](#43-scale-consistent-but-still-not-metric), most simply a metric depth model and a median ratio.

### 10.9 Training recipe and data

- **Size:** about 1.2 B parameters, $L = 24$ alternating layer pairs.
- **Optimization:** AdamW for 160K iterations, cosine learning-rate schedule with peak $2\times10^{-4}$ and 8K warm-up steps, gradient-norm clipping at 1.0, bfloat16 precision, gradient checkpointing.
- **Batches:** each sample takes **2–24 random frames from one random scene**. That's why the model handles a variable number of views.
- **Augmentation:** images resized to a max side of 518 px with randomized aspect ratio (0.33–1.0), plus color jitter, Gaussian blur, and grayscale.
- **Compute:** 64 A100 GPUs for about 9 days.
- **Data:** a broad mix of indoor/outdoor, real/synthetic, static/dynamic 3D-annotated datasets: Co3Dv2, BlendedMVS, DL3DV, MegaDepth, Kubric, WildRGB, ScanNet, HyperSim, Mapillary, Habitat, Replica, MVS-Synth, PointOdyssey, Virtual KITTI, Aria Synthetic Environments, Aria Digital Twin, and an Objaverse-like set of artist-made assets. Labels come from sensors, synthetic rendering, or SfM. In scale and diversity this is comparable to MASt3R's training data. So VGGT's edge comes mainly from architecture and multi-view training, not just more data.

### 10.10 Results

**Camera pose estimation.** 10 random frames per scene; AUC@30, higher is better. AUC@30 measures, for every pair of images, the angular error of the predicted relative rotation and translation direction. It integrates the fraction of pairs below each error threshold from 0° to 30°. Times are on one H100. No method was trained on RealEstate10K, so that column tests generalization.

| Method | RealEstate10K (unseen) | CO3Dv2 | Time |
| --- | --- | --- | --- |
| COLMAP + SuperPoint/SuperGlue | 45.2 | 25.3 | ~15 s |
| DUSt3R (with global alignment) | 67.7 | 76.7 | ~7 s |
| MASt3R (with global alignment) | 76.4 | 81.8 | ~9 s |
| VGGSfM v2 (with BA) | 78.9 | 83.4 | ~10 s |
| Fast3R (feed-forward, concurrent work) | 72.7 | 82.5 | ~0.2 s |
| **VGGT, feed-forward** | **85.3** | **88.2** | **~0.2 s** |
| **VGGT + bundle adjustment** | **93.5** | **91.8** | ~1.8 s |

What stands out:
- The single forward pass beats every optimization-based method while being about 50× faster.
- The gain is **larger on the unseen dataset**, which suggests genuine generalization.
- Adding BA still helps a lot.

BA is also *fast* here, because VGGT's cameras and depths are already an excellent initialization. The 3D points for the tracked correspondences can be read straight off the predicted depth maps, so no separate triangulation from scratch is needed. In the paper, the correspondences come from VGGT's own tracking head.

Two practical caveats:
- **BA refines less than you might think.** It refines the **cameras and the sparse tracked points**. It does not, by itself, refine every pixel's depth; the dense depth maps stay as predicted unless you re-fuse or re-optimize them.
- **The released demo differs from the paper.** The repo's `demo_colmap.py --use_ba` runs VGGT, then BA, and exports COLMAP-format files. For efficiency, it uses the **VGGSfM tracker** for correspondences, *not* VGGT's tracking head.

**Multi-view depth (DTU)**, Chamfer-style "overall" error, lower is better. VGGT, **without being given cameras**, scores 0.382. Methods that *are* given ground-truth cameras score 0.295–0.578, so VGGT is in their range. DUSt3R, the other camera-free method, scores 1.741.

**Point maps (ETH3D)**, overall error, lower is better: DUSt3R 1.005 (~7 s), MASt3R 0.826 (~9 s), VGGT point head 0.709, **VGGT depth + camera 0.677** (~0.2 s). Before scoring, each predicted cloud is aligned to the ground truth with a **similarity transform**: the best rotation, translation, and scale, via the Umeyama algorithm. So these numbers measure **shape and relative-pose accuracy, not metric scale**. The 0.677 vs. 0.709 gap is a good reason to build clouds from depth + cameras. It says nothing about getting meters right.

**Two-view matching (ScanNet-1500).** Its tracking head, though not built for two views, beats the specialized matcher RoMa: pose AUC@5 33.9 vs. 31.8.

**Qualitatively**, it handles cases that break classical pipelines:
- **An oil painting:** no true 3D, but it outputs a plausible plane.
- **Two images with no overlap.** Read this one carefully. With no shared content, the relative pose is **not geometrically determined** by anything in the images; the result is a *plausible reconstruction learned from priors*, not a measurement.
- **Repetitive or homogeneous textures** like deserts.

**As a backbone.** Fine-tuning VGGT's features improved the dynamic point tracker CoTracker on TAP-Vid. It also enabled feed-forward novel-view synthesis that doesn't need the input cameras.

### 10.11 Cost: runtime and memory

![VGGT backbone runtime and peak memory versus number of input frames on an H100: about 0.14 s and 3.6 GB at 10 frames, 1 s and 11 GB at 50 frames, 8.75 s and 41 GB at 200 frames.](assets/pc_vggt_runtime.jpg)

*Backbone runtime and peak GPU memory versus frame count, for 336×518 images on one H100 with FlashAttention-3. Data from the paper's Table 9; the heads add a little more. Original plot.*

| Frames | 1 | 10 | 50 | 100 | 200 |
| --- | --- | --- | --- | --- | --- |
| Time (s) | 0.04 | 0.14 | 1.04 | 3.12 | 8.75 |
| Peak memory (GB) | 1.9 | 3.6 | 11.4 | 21.2 | 40.6 |

**Reading it:**
- Up to ~50 frames it's essentially interactive.
- Runtime grows faster than linearly because of global attention's $(NK)^2$ term.
- Memory, thanks to FlashAttention, grows roughly linearly.
- A few hundred frames fit on one 80 GB GPU.
- In May 2026 the authors fixed a memory inefficiency in the released code that lets the same GPU handle roughly **2–3× more frames**. The table above is the paper's original measurement.

**For long videos** (thousands of frames) you must:
- **subsample keyframes** (e.g. 1–2 fps, or frames with enough motion); or
- **chunk** the video into overlapping windows, reconstruct each, and align the overlaps. **VGGT-Long** does this, with loop closure, for kilometer-scale driving sequences; or
- use a **streaming** variant (**StreamVGGT**: causal attention with cached tokens, so each new frame attends to the past).

### 10.12 Limitations

From the paper, plus practical experience:

- **Camera model.** No fisheye or panoramic images: it assumes a pinhole camera with a centered principal point. Heavily cropped images, whose principal point is off-center, violate this mildly.
- **Extreme rotations** between input views degrade accuracy.
- **Motion.** Minor non-rigid motion is tolerated, but **substantial** non-rigid motion fails: crowds, or a person filling the frame. Mask moving objects, or use dynamic-aware methods ([Section 8.5](#85-moving-objects)). The repo notes that simply setting unwanted pixels (sky, water, moving people) to black or white works, with even rough bounding boxes.
- **Scale.** Outputs are up to scale, not metric (10.8).
- **Length.** Memory limits the number of frames per pass (10.11).
- **Feed-forward accuracy ceiling.** BA still improves results, so for maximum accuracy treat VGGT as an excellent initializer rather than the final word.

### 10.13 Using VGGT on your video

Here is how VGGT solves the original problem: video in, colored point cloud and camera trajectory out. The calls below follow the official repository's README.

```python
import numpy as np, torch
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map

device = "cuda"
dtype = torch.bfloat16                      # Ampere or newer
model = VGGT.from_pretrained("facebook/VGGT-1B").to(device)

# 1. frames: extract e.g. 1-2 fps from the video beforehand (ffmpeg), keep <= ~100-200
images = load_and_preprocess_images(frame_paths).to(device)   # (N, 3, H, W) in [0, 1]

with torch.no_grad(), torch.cuda.amp.autocast(dtype=dtype):
    pred = model(images)                    # one forward pass

# 2. cameras: OpenCV convention, camera-from-world  (X_c = R X_w + t)
extrinsic, intrinsic = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
extrinsic = extrinsic[0].float().cpu().numpy()      # (N, 3, 4) = [R | t]
intrinsic = intrinsic[0].float().cpu().numpy()      # (N, 3, 3) = K

# 3. points: depth + cameras (more accurate than the point-map head)
depth = pred["depth"][0].float().cpu().numpy()      # (N, H, W, 1)
conf  = pred["depth_conf"][0].float().cpu().numpy() # (N, H, W)
world = unproject_depth_map_to_point_map(depth, extrinsic, intrinsic)  # (N, H, W, 3)

# 4. colors + confidence filtering
rgb  = images.permute(0, 2, 3, 1).float().cpu().numpy()             # (N, H, W, 3)
keep = conf > np.percentile(conf, 50)       # drop the least confident half
points, colors = world[keep], rgb[keep]

# 5. trajectory: camera centers C_i = -R_i^T t_i
R, t = extrinsic[:, :, :3], extrinsic[:, :, 3]
centers = -np.einsum("nji,nj->ni", R, t)    # (N, 3), in camera-1 coordinates
```

`model(images)` returns cameras, depth maps, and point maps, each with confidences. It returns **tracks only if you also pass `query_points`**, the pixels you want followed.

**Then, in this order.** If you plan to use the bundle-adjustment path in step 3, run it first and apply steps 1–2 to *its* outputs.
1. **Optionally make it metric, *before* fusing.** Run a metric depth model (Depth Pro, MoGe-2) on a few frames. Compare on **matching pixels**: resize/crop its output the same way `load_and_preprocess_images` did, and keep only valid, confident, static pixels. Compute $s = \mathrm{median}\big(D^{\mathrm{metric}} / D^{\mathrm{VGGT}}\big)$ and multiply all points **and camera centers** by $s$. If you will TSDF-fuse from depth maps instead of fusing points, scale the **depth maps and camera translations** $\mathbf{t}_i$ by $s$. That also scales the centers, since $\mathbf{C}_i = -R_i^\top\mathbf{t}_i$. Treat the result as an **estimated** metric scale.
2. **Fuse and clean.** Voxel-downsample the points (or TSDF-fuse the depth maps, [Section 8.3](#83-fusing-many-depth-maps-into-one-cloud)) and save a `.ply`. The voxel size is in whatever units the cloud is in. "1 cm" only makes sense after step 1; otherwise express it in reconstruction units, e.g. 0.5% of the scene's extent.
3. **Optionally refine.** The repo's `demo_colmap.py --use_ba` runs bundle adjustment over cameras and sparse points (using the VGGSfM tracker, see 10.10) and exports COLMAP files. These feed directly into Gaussian splatting tools; see [Gaussian Splatting](gaussian-splatting.md).

   Note that it is a **separate path**, not an in-place upgrade of the snippet above:
   - It reloads the images with its own preprocessing (square-padded) and **reruns VGGT**.
   - Its output is a refined **sparse** reconstruction, so it does not update your dense cloud.

   To get one dense cloud consistent with the refined cameras, rebuild it from depth maps and refined cameras that share the **same pixel grid and the same scale**. For example, back-project that run's own depth maps with its refined intrinsics and extrinsics, rescaled to the resolution the cameras refer to.

---

## 11. After VGGT: Where the Field Went

VGGT kicked off a fast-moving line of work. Briefly, so you can recognize the names (each can be expanded on request):

- **π³ (Pi3, 2025)** removes VGGT's special reference frame. It is **fully permutation-equivariant**: it predicts each frame's camera pose and a *local* point map, defined only up to one global similarity transform. The argument: forcing frame 1 to be the world origin is an arbitrary bias that hurts when frame 1 happens to be a poor view.
- **MapAnything (Meta, 2025)** targets **metric-scale** output and accepts **optional extra inputs** when you have them: intrinsics, poses, depth, from a calibrated rig or a phone's VIO. It uses a factored output: per-view ray directions, depth along those rays, poses, and a single metric scale factor.
- **Depth Anything 3 (ByteDance, Nov 2025)** pushes minimalism further. A plain DINO transformer predicts, for any number of views, a **depth map plus a per-pixel ray map**: each pixel's ray origin and direction, which together encode the camera without a separate camera head. It reports about 36% better pose accuracy and 24% better geometry than VGGT on its own benchmark, and better monocular depth than Depth Anything 2.
- **Long and streaming video:** VGGT-Long (chunk, align, loop-close) and StreamVGGT (causal, cached), mentioned in [Section 10.11](#1011-cost-runtime-and-memory).
- **VGGT-Omega (May 2026)**, the original authors' successor model, announced in the VGGT repository. Not covered here.

The shared trend: **less test-time optimization, more learned geometry, simpler targets** (depth + rays), with optional BA as a final polish.

---

## 12. Choosing a Method

| Your situation | Good default | Why |
| --- | --- | --- |
| **Single image** | MoGe-2 or Depth Pro → back-project with *its* focal length | Metric depth + predicted FOV; no 90° guess, no shift warping. |
| **Short clip, static scene** (up to ~100–200 keyframes) | **VGGT** (optionally + BA), or Depth Anything 3 / π³ | Seconds, robust, cameras + dense points together. |
| **Long video, static scene** | DROID-SLAM / MASt3R-SLAM, COLMAP/GLOMAP on subsampled frames, or VGGT-Long | Memory limits for one-shot models; SLAM and SfM scale to thousands of frames. |
| **Casual handheld video with moving people** | **MegaSaM** (or CUT3R / MonST3R for 4D) | Motion-aware poses, depth priors where parallax is weak. |
| **Need metric scale** | Any of the above + metric depth median ratio; IMU/VIO if available; MapAnything | Video alone can't give meters ([Section 4.3](#43-scale-consistent-but-still-not-metric)). |
| **Maximum accuracy, offline** | COLMAP/GLOMAP + MVS, or VGGT initialization + BA | Optimization still adds accuracy on top of feed-forward. |
| **Real-time robot / AR** | ORB-SLAM3 (VIO), DPVO, MASt3R-SLAM | Online, bounded latency. |
| **Photorealistic novel views** | Any of the above for poses → [Gaussian Splatting](gaussian-splatting.md) | A point cloud is geometry; splats add view-dependent appearance. |

---

## 13. An End-to-End Recipe for the Original Problem

**Input:** a video of a mostly static scene. **Output:** a colored point cloud plus the camera trajectory, in (estimated) meters.

1. **Extract frames** at 1–2 fps, or pick keyframes with enough motion between them, and **record each frame's timestamp**. Drop blurry frames, e.g. those with low variance of the Laplacian, a simple sharpness score. Aim for ≤ ~150 frames.
2. **Mask moving objects** if present: segment people and cars, and set those pixels to black.
3. **Run VGGT** to get per-frame $K_i$, $(R_i, \mathbf{t}_i)$, depth $D_i$, and confidence.
4. **(Optional) bundle adjustment** for extra accuracy, e.g. via `demo_colmap.py --use_ba`. It refines the cameras and the sparse tracked points, not every pixel's depth. It is a separate run with its own preprocessing. So if you use it, do steps 5–8 with **that run's** depth maps and refined cameras, on a shared pixel grid and scale, rather than mixing them with step 3's outputs.
5. **Back-project** depth with cameras into camera-1 coordinates; attach pixel colors.
6. **Filter** by confidence, and drop flying pixels at depth edges.
7. **Metric scale:** run Depth Pro or MoGe-2 on a handful of frames. Compute the median ratio $s$ against VGGT's depths **on matching pixels** (same resize/crop; valid, confident, static regions only). Scale points **and** camera centers by $s$. If you will TSDF-fuse in step 8, scale the **depth maps and camera translations** instead, so the voxel size really is in meters.
8. **Fuse:** voxel-downsample the scaled points (1–2 cm, now meaningful because step 7 put the cloud in meters), or TSDF-fuse the scaled depth maps for a smooth surface.
9. **Export** the cloud as `.ply` and the trajectory as timestamped $(\mathbf{C}_i, R_i^\top)$ pairs, or in COLMAP format, ready for Gaussian splatting.

**Note: this is a *keyframe* trajectory.** Because step 1 subsampled the video, you get poses only for the frames you kept. For a pose at every original frame, you have two options:
- register the omitted frames against the reconstruction (PnP against the cloud, [Section 5.5](#55-pnp-locating-a-new-camera-against-known-3d-points));
- run a SLAM/tracking pass over all frames, initialized from the keyframes.

Interpolating between keyframe timestamps is a rough fallback.

If the video is long or very dynamic, swap step 3 for MegaSaM or DROID-SLAM to get the poses, then use Family C ([Section 8](#8-family-c-monocular-depth-priors--poses)) for dense points.

---

## 14. Takeaways

- **The camera model is everything.** A pixel defines a ray, and depth picks the point on it: $\mathbf{X} = Z K^{-1}[u, v, 1]^\top$. Adding pose, $\mathbf{X}_w = R^\top(\mathbf{X}_c - \mathbf{t})$, puts many frames in one world.
- **Single image:** "depth + back-project" is correct, but **relative depth has an unknown shift, not just scale**, and a **wrong FOV stretches the scene anisotropically**. Both warp the *shape*. Use models that predict metric depth and the camera (Depth Pro, UniDepth, MoGe-2).
- **Video gives parallax.** Depth becomes a *measurement* ($Z = fB/d$), with error growing as $Z^2$ and shrinking with baseline. You also get coverage, denoising, and self-calibrated intrinsics.
- **Video gives a consistent scale, not a metric one.** Scaling the world and the camera motion together leaves every pixel unchanged. Meters need one extra cue: a metric depth prior, an IMU, stereo, or a known object.
- **The classical toolkit:** correspondences → RANSAC → essential matrix (relative pose up to scale) → triangulation → PnP → **bundle adjustment** (minimize reprojection error over everything). SfM runs it offline; SLAM runs it online with loop closure against drift.
- **Your idea, done right (Family C):** get poses from SfM/SLAM, align each frame's monocular depth to the shared scale with a 2-parameter fit, back-project, and fuse with voxels or TSDF. MegaSaM is the robust modern version.
- **Feed-forward models (Family D)** predict **point maps**, 3D points in a shared frame, from which cameras fall out. DUSt3R did it for pairs; **VGGT** does it for hundreds of views in one pass.
- **VGGT in one breath:** DINO patch tokens + a camera token + 4 register tokens per frame, a special token set marking the reference frame, **24 pairs of frame-wise and global self-attention**, a camera head (quaternion, translation, FOV), and DPT heads (depth, point map, confidence, track features). It is trained with multi-task, confidence-weighted losses on scale-normalized ground truth. **Build the cloud from depth + cameras, not the point-map head.** It is up to scale, about 0.2 s for 10 frames, and still improved by BA.

---

## 15. Sources

**The VGGT paper and code**
- Wang et al., *VGGT: Visual Geometry Grounded Transformer*, CVPR 2025 (Best Paper). [arXiv:2503.11651](https://arxiv.org/abs/2503.11651) · [code](https://github.com/facebookresearch/vggt) · [project page](https://vgg-t.github.io/)

**Feed-forward 3D reconstruction**
- Wang et al., *DUSt3R: Geometric 3D Vision Made Easy*, CVPR 2024. [arXiv:2312.14132](https://arxiv.org/abs/2312.14132)
- Leroy et al., *Grounding Image Matching in 3D with MASt3R*, ECCV 2024. [arXiv:2406.09756](https://arxiv.org/abs/2406.09756)
- Wang & Agapito, *3D Reconstruction with Spatial Memory* (Spann3R). [arXiv:2408.16061](https://arxiv.org/abs/2408.16061)
- Wang et al., *Continuous 3D Perception Model with Persistent State* (CUT3R), CVPR 2025. [arXiv:2501.12387](https://arxiv.org/abs/2501.12387)
- Yang et al., *Fast3R: Towards 3D Reconstruction of 1000+ Images in One Forward Pass*, CVPR 2025. [arXiv:2501.13928](https://arxiv.org/abs/2501.13928)
- Zhang et al., *MonST3R: A Simple Approach for Estimating Geometry in the Presence of Motion*, ICLR 2025. [arXiv:2410.03825](https://arxiv.org/abs/2410.03825)
- Wang et al., *π³: Permutation-Equivariant Visual Geometry Learning*, 2025. [arXiv:2507.13347](https://arxiv.org/abs/2507.13347)
- Keetha et al., *MapAnything: Universal Feed-Forward Metric 3D Reconstruction*, 2025. [arXiv:2509.13414](https://arxiv.org/abs/2509.13414)
- Lin et al., *Depth Anything 3: Recovering the Visual Space from Any Views*, 2025. [arXiv:2511.10647](https://arxiv.org/abs/2511.10647)
- Deng et al., *VGGT-Long*, 2025. [arXiv:2507.16443](https://arxiv.org/abs/2507.16443) · Zhuo et al., *Streaming 4D Visual Geometry Transformer* (StreamVGGT), 2025. [arXiv:2507.11539](https://arxiv.org/abs/2507.11539)

**Monocular depth and camera estimation**
- Yang et al., *Depth Anything V2*, 2024. [arXiv:2406.09414](https://arxiv.org/abs/2406.09414)
- Bochkovskii et al., *Depth Pro: Sharp Monocular Metric Depth in Less Than a Second*, 2024. [arXiv:2410.02073](https://arxiv.org/abs/2410.02073)
- Piccinelli et al., *UniDepth: Universal Monocular Metric Depth Estimation*, CVPR 2024. [arXiv:2403.18913](https://arxiv.org/abs/2403.18913)
- Hu et al., *Metric3Dv2*, 2024. [arXiv:2404.15506](https://arxiv.org/abs/2404.15506)
- Wang et al., *MoGe*, CVPR 2025. [arXiv:2410.19115](https://arxiv.org/abs/2410.19115) · *MoGe-2*, 2025. [arXiv:2507.02546](https://arxiv.org/abs/2507.02546)

**SfM, SLAM, and video depth**
- Schönberger & Frahm, *Structure-from-Motion Revisited*, CVPR 2016 (COLMAP). [colmap.github.io](https://colmap.github.io/)
- Pan et al., *Global Structure-from-Motion Revisited* (GLOMAP), ECCV 2024. [arXiv:2407.20219](https://arxiv.org/abs/2407.20219)
- Campos et al., *ORB-SLAM3*, 2021. [arXiv:2007.11898](https://arxiv.org/abs/2007.11898)
- Engel, Koltun & Cremers, *Direct Sparse Odometry*, 2016. [arXiv:1607.02565](https://arxiv.org/abs/1607.02565)
- Teed & Deng, *DROID-SLAM*, NeurIPS 2021. [arXiv:2108.10869](https://arxiv.org/abs/2108.10869) · *Deep Patch Visual Odometry*, 2023. [arXiv:2208.04726](https://arxiv.org/abs/2208.04726)
- Murai, Dexheimer & Davison, *MASt3R-SLAM*, CVPR 2025. [arXiv:2412.12392](https://arxiv.org/abs/2412.12392)
- Luo et al., *Consistent Video Depth Estimation*, SIGGRAPH 2020. [arXiv:2004.15021](https://arxiv.org/abs/2004.15021) · Kopf et al., *Robust Consistent Video Depth Estimation*, CVPR 2021. [arXiv:2012.05901](https://arxiv.org/abs/2012.05901)
- Li et al., *MegaSaM: Accurate, Fast, and Robust Structure and Motion from Casual Dynamic Videos*, CVPR 2025. [arXiv:2412.04463](https://arxiv.org/abs/2412.04463)

**Architecture pieces used by VGGT**
- Ranftl et al., *Vision Transformers for Dense Prediction* (DPT), ICCV 2021. [arXiv:2103.13413](https://arxiv.org/abs/2103.13413)
- Darcet et al., *Vision Transformers Need Registers*, ICLR 2024. [arXiv:2309.16588](https://arxiv.org/abs/2309.16588)
- Karaev et al., *CoTracker: It is Better to Track Together*, ECCV 2024. [arXiv:2307.07635](https://arxiv.org/abs/2307.07635)

**Textbook**
- Hartley & Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004. The standard reference for epipolar geometry, triangulation, and bundle adjustment.

*All figures in this note are original, generated by [`scripts/make_pointcloud_figs.py`](scripts/make_pointcloud_figs.py). Numbers in the VGGT tables are from the paper.*
