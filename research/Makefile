CXX ?= c++
CXXFLAGS ?= -O3
COMMON := -std=c++17 -fPIC -shared -fno-fast-math -ffp-contract=off -Wall -Wextra -pedantic

.PHONY: all test
all: interval_native.so

interval_native.so: interval_native.cpp
	$(CXX) $(CXXFLAGS) $(COMMON) $< -o $@

test: all
	python3 -B -m unittest discover -s . -p 'test_*.py' -v

xgb_slice.so: xgb_slice.cpp
	$(CXX) $(CXXFLAGS) $(COMMON) $< -o $@

.PHONY: xgb-test
xgb-test: xgb_slice.so
	python3 -B -m unittest discover -s xgb_tests -v

.PHONY: external-test
external-test: interval_native.so
	python3 -B -m unittest discover -s external_tests -v

.PHONY: evidence-test
evidence-test: xgb_slice.so
	PYTHONPATH=.. python3 -B -m unittest discover -s evidence_tests -v

.PHONY: contrast-test
contrast-test: xgb_slice.so
	PYTHONPATH=.. python3 -B -m unittest discover -s contrast_tests -v

.PHONY: display-test
display-test: xgb_slice.so
	python3 -B -m unittest discover -s display_tests -v

.PHONY: support-test
support-test: interval_native.so xgb_slice.so
	python3 -B -m unittest discover -s support_tests -v

.PHONY: verify summary-test core-test test-all
verify:
	python3 -I -S -B verify_results.py

summary-test: verify
	python3 -B -m unittest discover -s summary_tests -v

core-test: summary-test test xgb-test evidence-test contrast-test display-test support-test

test-all: core-test external-test
