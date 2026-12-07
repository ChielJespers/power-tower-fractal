all:
	nvcc -g -o powtowfrac main.cu -lgd -lm -ldl

# Native macOS port (Metal compute shaders; see metal/README.md).
# .PHONY: without it the metal/ directory shadows the target name.
.PHONY: metal
metal:
	$(MAKE) -C metal