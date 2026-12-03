PREFIX ?= $(HOME)/.local
BINDIR := $(PREFIX)/bin
DATADIR := $(PREFIX)/share/token-analytics
TARGET := $(BINDIR)/token-analytics
TEMPLATE := $(DATADIR)/template.html

.PHONY: test install uninstall

test:
	python3 test_token_analytics.py -v

install:
	mkdir -p "$(BINDIR)" "$(DATADIR)"
	rm -f "$(TARGET)"
	install -m 755 token_analytics.py "$(TARGET)"
	install -m 644 template.html "$(TEMPLATE)"

uninstall:
	rm -f "$(TARGET)" "$(TEMPLATE)"
