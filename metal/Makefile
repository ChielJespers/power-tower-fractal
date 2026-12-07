# Build the Metal port (no Xcode required — Shaders.metal is compiled at runtime).
# Requires only the Command Line Tools (swiftc).

SWIFTCC ?= swiftc
SWIFTFLAGS ?= -O

powertower-metal: main.swift
	$(SWIFTCC) $(SWIFTFLAGS) -o powertower-metal main.swift \
		-framework Metal -framework CoreGraphics -framework ImageIO

.PHONY: clean
clean:
	rm -f powertower-metal