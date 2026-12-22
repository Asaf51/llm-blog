# %% [meta]
# {"slug": "p2-spin-a-cube", "page": "p2-vectors-and-matrices.html", "label": "Primer 2",
#  "title": "Spin a cube with one matrix",
#  "time": "about 45 minutes", "needs": "any laptop, `numpy` and `matplotlib`",
#  "get": "a tumbling cube and a spinning doughnut, moved by your own matrices",
#  "files": ["spin.gif", "orders.gif", "doughnut.gif"]}
# %% [intro]
# 3-D games turn their worlds with small matrices. You will do the same. First you spin a cube, which is only 8 points. Then you use the same line of code to spin a doughnut, which is 2,000 points.
#
# There is no 3-D library here. You only need the rotation matrix from this chapter.
#
# {file:doughnut.gif A doughnut with pink icing, made of 2,000 dots, tumbling in space}
# %% [step] A cube is eight points
# A corner of the cube is a vector of 3 numbers: x goes to the right, y goes away from you, and z goes up. Stack the 8 corners as rows, and you have a matrix. Which shape will it have?
#
# A screen is flat. So the drawing uses only x and z, and leaves out y.
# %% [code]
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import Image

cube = np.array([[x, y, z] for x in [-1, 1] for y in [-1, 1] for z in [-1, 1]])
print(cube.shape)

edge_color = {-2: "#7b5cd6", 0: "#5a6b8c", 2: "#e8833a"}  # bottom, side, top

def draw_cube(ax, points, title=""):
    ax.clear()
    ax.set(xlim=(-1.8, 1.8), ylim=(-1.8, 1.8), aspect="equal", title=title)
    ax.axis("off")
    for i in range(8):
        for j in range(i):
            if np.sum(cube[i] != cube[j]) == 1:       # these two share an edge
                color = edge_color[cube[i, 2] + cube[j, 2]]
                ax.plot(points[[i, j], 0], points[[i, j], 2], color, lw=4)

fig, ax = plt.subplots(figsize=(3, 3))
draw_cube(ax, cube)
plt.show()
# %% [see]
# {out:1}
#
# {img:1 A square with an orange top edge, a purple bottom edge and two grey sides}
#
# Only a square? You look at the cube exactly from the front. The 4 corners at the back hide behind the 4 corners at the front.
# %% [step] Turn all points at once
# Let the cube spin like a merry-go-round. Then z stays the same, and only x and y change. That is the 2-D rotation from this chapter, with one more row and one more column for z. The last row and the last column are 0, 0, 1, because z must stay as it is.
#
# The points are rows, just like the tokens in this chapter. So one matrix product turns all of them.
# %% [code]
def spin(t):                  # t is the angle in radians
    c, s = np.cos(t), np.sin(t)
    #?[ return a 3 x 3 matrix: rotate x and y with c and s, keep z as it is
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]])
    #?]

R = spin(np.radians(30))
turned = cube @ R.T  #? all 8 corners at once. Think of Y = X W^T
print(cube.shape, "@", R.T.shape, "->", turned.shape)

fig, ax = plt.subplots(figsize=(3, 3))
draw_cube(ax, turned)
plt.show()
# %% [see]
# Eight points went in, and eight points came out. The cube turned by 30 degrees, and now you see all four grey edges.
#
# {out:1}
#
# {img:1 A wide rectangle with four upright grey lines}
# %% [step] Make it move
# A film is many pictures, each with a slightly bigger angle. This cell makes 60 pictures for one full turn and saves them as a GIF.
# %% [code]
def film(name, fig, draw):
    angles = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    FuncAnimation(fig, draw, angles).save(name, writer="pillow", fps=15)
    plt.close(fig)

def one_spin(t):
    draw_cube(ax, cube @ spin(t).T)

fig, ax = plt.subplots(figsize=(3, 3))
film("spin.gif", fig, one_spin)
Image("spin.gif")
# %% [see]
# It moves! But it looks flat and dull. You see four sticks that slide left and right. Is this really a cube?
#
# {file:spin.gif A flat rectangle with grey lines that slide left and right}
#
# The reason is in your matrix. The last row keeps z as it is, so no point ever goes up or down. The orange top stays a line forever.
# %% [step] Two turns in one matrix
# The cube needs a second turn, around another axis. The function `tip` tips the cube towards you or away from you. Compare it with your `spin`: now x stays the same.
#
# You do not have to move the points twice. Multiply the two matrices first, and you get one matrix that does both. Remember from this chapter: the matrix on the right acts first. Make both orders. Will they look the same?
# %% [code]
def tip(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0,  0],
                     [0, c, -s],
                     [0, s,  c]])

def both_orders(t):
    A = tip(t) @ spin(t)  #? one matrix: first spin, then tip
    B = spin(t) @ tip(t)  #? one matrix: first tip, then spin
    draw_cube(axes[0], cube @ A.T, "first spin, then tip")
    draw_cube(axes[1], cube @ B.T, "first tip, then spin")

fig, axes = plt.subplots(1, 2, figsize=(6, 3.2))
film("orders.gif", fig, both_orders)
Image("orders.gif")
# %% [see]
# Now it is a cube, and it really tumbles. It is still one matrix product per picture.
#
# {file:orders.gif Two tumbling cubes side by side. They move in different ways}
#
# The two cubes use the same two turns, but they move differently. Watch the grey edges. On the left they always stand upright on the screen. On the right they lean. The order matters. The two cubes only agree at the start and after half a turn.
# %% [step] From 8 points to 2,000
# Does this work for a prettier shape? The first lines make a doughnut: 80 small circles with 25 points each. Every point also gets an arrow of length 1 that points straight out of the dough.
#
# The arrows are for the light. If an arrow lines up with the direction of the lamp, that point is bright. You know a number that tells you how well two arrows line up.
# %% [code]
circle = np.linspace(0, 2 * np.pi, 80, endpoint=False)
small = np.linspace(0, 2 * np.pi, 25, endpoint=False)
a, b = [g.ravel() for g in np.meshgrid(circle, small)]
ring = np.stack([np.cos(a), np.sin(a), 0 * a], axis=1)
up = np.array([0, 0, 1])
arrows = ring * np.cos(b)[:, None] + up * np.sin(b)[:, None]
doughnut = ring + 0.5 * arrows
print(doughnut.shape)

icing = arrows[:, 2] > 0.2 * np.sin(5 * a)             # upper half, wavy edge
colors = np.where(icing[:, None], [0.95, 0.45, 0.65], [0.85, 0.6, 0.3])
lamp = np.array([-0.5, -0.7, 0.5])                     # left, front, above

def draw_doughnut(t):
    R = tip(t) @ spin(t)
    points = doughnut @ R.T  #? the same line as for the cube
    light = (arrows @ R.T) @ lamp  #? turn the arrows too, then dot with lamp
    shade = np.round(np.clip(0.6 + 0.4 * light, 0.2, 1), 1)
    far_first = np.argsort(-points[:, 1])          # near dots cover far ones
    x, y, z = points[far_first].T
    ax.clear()
    ax.set(xlim=(-1.6, 1.6), ylim=(-1.6, 1.6))
    ax.axis("off")
    ax.scatter(x, z, s=130, lw=0, c=(colors * shade[:, None])[far_first])

fig = plt.figure(figsize=(3, 3))
ax = fig.add_axes([0, 0, 1, 1])
film("doughnut.gif", fig, draw_doughnut)
Image("doughnut.gif")
# %% [see]
# {out:1}
#
# {file:doughnut.gif The doughnut tumbles, and the light stays on the upper left}
#
# The matrix still has only 9 numbers. It does not care if it moves 8 points or 2,000. Your line of code did not change at all.
# %% [play]
# - **Change the dance.** Use `tip(2 * t) @ spin(t)`, or join three matrices. Use whole numbers such as 2 or 3. Then the cube ends where it started, and the film repeats without a jump.
# - **Add sprinkles.** Give some random points a new color: `colors[r.choice(2000, 80)] = [1, 1, 1]`, with `r = np.random.default_rng(0)`.
# - **Break the matrix.** Change one number in `spin`, for example the 1 to 0.3. What happens to the cube, and why?
# - **Turn back.** Use `cube @ R` without the `.T`. Which way does the cube turn now? This chapter told you why.
# - **Spin your own photo.** Shrink it to 45 by 45 pixels. Every pixel is one point with y = 0, and it keeps its own color.
# %% [end]
# You moved 2,000 points with 9 numbers and one `@`. An LLM layer works the same way: `X @ W.T` sends all tokens of a text through one matrix, with one row per token. Many models also rotate vectors, to know how far apart two words are ([Chapter 5](05-attention.html#rope-position-as-rotation)).
