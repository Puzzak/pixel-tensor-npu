CC ?= clang
CFLAGS ?= -O2 -Wall -Wextra -Wno-unused-parameter -std=gnu11
SRC = main.c llm.c tools.c local.c util.c risk.c voice.c cJSON.c

agentc: $(SRC) agentc.h
	$(CC) $(CFLAGS) -o $@ $(SRC) -lcurl -lreadline -ldl -lpthread -lm

install: agentc
	cp agentc $(HOME)/agents/build/agentc.new && mv -f $(HOME)/agents/build/agentc.new $(HOME)/agents/build/agentc
	ln -sfn $(HOME)/agents/build/agentc $(PREFIX)/bin/agentc

# unit test of the approval rules (no model needed)
test: risk_test.c risk.c util.c cJSON.c agentc.h
	$(CC) $(CFLAGS) -o risk_test risk_test.c risk.c util.c cJSON.c -lm && ./risk_test

clean:
	rm -f agentc risk_test

.PHONY: install clean test
