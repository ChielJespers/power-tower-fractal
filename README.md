# Power Tower Fractal

Quickly generating images used by Tycho Neve in his videos: [video](https://www.youtube.com/watch?v=xTN0K7EEa4c&t=1126s). See http://tetration.org/ to see the theory of what this is all about.

# Zoom of the spiral region

Parameters:

sharpness=10000,
maxIter=500

reStart = -0.193,
reEnd = -0.183,
imStart = 0.23,
imEnd = 0.24

[Spiral](https://youtu.be/aN6lpqwHddw)

# Native macOS (Metal) port

The `metal/` directory contains an Apple Silicon port of the three CUDA
renderers (`main.cu`, `linzoom.cu`, `color.cu`) as Metal compute shaders.
Deep-zoom precision is emulated with a double-float (48-bit) representation,
with automatic float32 selection for coarse domains. Build and run:

```sh
make metal
./metal/powertower-metal --help
```

See [metal/README.md](metal/README.md) for details, options, and known
divergences from the CUDA originals.
