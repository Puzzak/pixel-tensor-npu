CC ?= clang
CFLAGS ?= -O2 -Wall
CORE = ../../core
CJSON = ../../apps/agentc
SRC = lfm_serve.c engine.c chat.c tok.c $(CJSON)/cJSON.c pack24.c $(CORE)/src/npu_g6.c $(CORE)/src/npu_g6_pack.c
lfm_serve: $(SRC) engine.h chat.h tok.h pack24.h unicode_flags.h webui.html
	$(CC) $(CFLAGS) -I$(CORE)/include -I$(CJSON) -o $@ $(SRC) -ldl -lm -lzstd
clean:
	rm -f lfm_serve
