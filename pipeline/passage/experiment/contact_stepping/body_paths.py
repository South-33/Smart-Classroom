"""Matched physical controls planned against measured body envelopes."""
import math


def paths(peak):
    """Sequential crossing, curved corridor approach and smooth U-turn.

    Times are milliseconds. First actor traverses centrally before the second
    reaches the doorway; second shares prefix and endpoint across all arms.
    """
    duration=11000.; first_x=2.55; home=-.93; speed=1.1
    first=[(0.,first_x,home),(2500.+home/speed*1000,first_x,home),
           (2500.,first_x,0.),(2500.+2400/speed,first_x,2.4),(duration,first_x,2.4)]
    x=2.22; radius=.15; approach_radius=.25; start_x=1.1; t=2100.; y=home
    second=[(0.,start_x,y),(t,start_x,y)]
    def append(x,y,dt):
        nonlocal t
        t+=dt; second.append((t,x,y))
    append(x-approach_radius,y,(x-approach_radius-start_x)/speed*1000)
    for j in range(1,25):
        a=math.pi*j/48
        append(x-approach_radius+approach_radius*math.sin(a),home+approach_radius*(1-math.cos(a)),approach_radius*math.pi/48/.55*1000)
    y=home+approach_radius
    turn_y=peak-radius
    append(x,turn_y,(turn_y-y)/speed*1000)
    for j in range(1,33):
        a=math.pi*j/32
        append(x+radius*(1-math.cos(a)),turn_y+radius*math.sin(a),radius*math.pi/32/.50*1000)
    append(x+2*radius,home,(turn_y-home)/speed*1000)
    second.append((duration,x+2*radius,home))
    if any(b[0]<=a[0] for path in (first,second) for a,b in zip(path,path[1:])):
        raise ValueError('nonmonotone path clock')
    return first,second
