PREFIX ?= $(HOME)/.local
BINDIR := $(PREFIX)/bin
TARGET := $(BINDIR)/token-analytics

.PHONY: test install uninstall

test:
	python3 test_token_analytics.py -v

install:
	mkdir -p "$(BINDIR)"
	rm -f "$(TARGET)"
	install -m 755 token_analytics.py "$(TARGET)"

uninstall:
	rm -f "$(TARGET)"
