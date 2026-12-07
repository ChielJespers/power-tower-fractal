all:
	nvcc -g -o powtowfrac main.cu -lgd -lm -ldl

# Native macOS port (Metal compute shaders; see metal/README.md).
metal:
	$(MAKE) -C metal