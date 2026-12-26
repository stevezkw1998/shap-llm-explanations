CXX ?= c++
CXXFLAGS ?= -O3
COMMON := -std=c++17 -fPIC -shared -fno-fast-math -ffp-contract=off -Wall -Wextra -pedantic

.PHONY: all test
all: interval_native.so

interval_native.so: interval_native.cpp
	$(CXX) $(CXXFLAGS) $(COMMON) $< -o $@

test: all
	python3 -B -m unittest discover -s . -p 'test_*.py' -v
