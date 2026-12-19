CC ?= clang
RT = ../..
CFLAGS ?= -O2 -Wall -I$(RT)/core/include
all: sd_gen qwen_gen
sd_gen: sd_gen.c $(RT)/core/src/npu_g6.c
	$(CC) $(CFLAGS) -o $@ $^ -ldl -lm -lz
qwen_gen: qwen_gen.c $(RT)/core/src/npu_g6.c
	$(CC) $(CFLAGS) -o $@ $^ -ldl -lm -lz -lpthread
clean:
	rm -f sd_gen qwen_gen
