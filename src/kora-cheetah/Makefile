CC      ?= cc
CFLAGS  ?= -O3 -std=c11 -Wall -Wextra -Iinclude -pthread
LDFLAGS ?= -pthread -lm

ifeq ($(OS),Windows_NT)
    LDFLAGS += -lws2_32 -lpsapi
endif

SRC = src/kernels.c src/pager.c src/zero_impact.c src/tokenizer.c src/transformer.c src/safetensors.c src/engine.c src/server.c src/main.c
ifeq ($(shell uname -s),Darwin)
    SRC += src/metal_backend.m
    LDFLAGS += -framework Metal -framework Foundation
endif
BIN ?= kora-cheetah

.PHONY: all clean test install

all: $(BIN)

$(BIN): $(SRC) include/cheetah.h include/compat.h src/kora_code_ui.h
	$(CC) $(CFLAGS) $(SRC) -o $(BIN) $(LDFLAGS)

test: $(BIN)
	./$(BIN) --self-test

install: $(BIN)
	install -d $(DESTDIR)/usr/local/bin
	install -m 0755 $(BIN) $(DESTDIR)/usr/local/bin/$(BIN)

clean:
	rm -f $(BIN) kora-cheetah.exe
