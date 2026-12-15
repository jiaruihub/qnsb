PYTHON ?= python
PLOTS = fig2_camera_ready appendix_arm_sweep x1_refinement appendix_window_time \
        x3_drift_qae x4_gate_noise x2_baselines x2h_horizon

.PHONY: test figures paper refresh-paper

test:
	$(PYTHON) -m pytest -q

# These commands read the archived runs and regenerate figures and summaries.
figures:
	$(PYTHON) experiments/fig2_camera_ready.py
	$(PYTHON) experiments/x1_analyze.py
	$(PYTHON) experiments/fig_appendix_window_time.py
	$(PYTHON) experiments/x3_drift_qae.py --plot-only
	$(PYTHON) experiments/x4_gate_noise.py --analyze
	$(PYTHON) experiments/x2_analyze.py
	$(PYTHON) experiments/x2h_analyze.py
	$(PYTHON) experiments/x6_request_accuracy.py --analyze

# A normal paper build uses the reviewed PDFs in manuscript/figures.
paper:
	$(MAKE) -C manuscript check
	cp manuscript/full.pdf full.pdf

# Use explicitly after changing the results. Check all exports before copying.
refresh-paper: figures
	@set -e; for plot in $(PLOTS); do \
	    test -s figures/$$plot.pdf; \
	    fonts=$$(pdffonts figures/$$plot.pdf); \
	    if [ -n "$$(printf '%s\n' "$$fonts" | tail -n +3)" ]; then \
	        echo "Check Cairo installation. Text in $$plot.pdf was not outlined."; exit 1; \
	    fi; \
	done
	cp $(addprefix figures/,$(addsuffix .pdf,$(PLOTS))) manuscript/figures/
	$(MAKE) paper
