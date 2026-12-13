"""Code-drawn mine and flag. (x, y) is the square's top-left corner, s its size."""


def draw_flag(canvas, x, y, s):
    canvas.create_line(x + s * .55, y + s * .2, x + s * .55, y + s * .75, width=2)
    canvas.create_polygon(x + s * .57, y + s * .18, x + s * .22, y + s * .34,
                          x + s * .57, y + s * .5, fill="#FF0000")
    canvas.create_rectangle(x + s * .3, y + s * .72, x + s * .75, y + s * .82, fill="black")


def draw_mine(canvas, x, y, s, faded=False):
    a, b, color = s * .18, s * .28, "#707070" if faded else "black"
    mid_x, mid_y = x + s / 2, y + s / 2
    canvas.create_line(x + a, mid_y, x + s - a, mid_y, width=2, fill=color)
    canvas.create_line(mid_x, y + a, mid_x, y + s - a, width=2, fill=color)
    canvas.create_oval(x + b, y + b, x + s - b, y + s - b, fill=color, outline=color)
    if not faded:
        canvas.create_rectangle(x + s * .37, y + s * .37, x + s * .47, y + s * .47,
                                fill="white", width=0)
