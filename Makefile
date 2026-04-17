CC      = gcc
CFLAGS  = -Wall -Wextra -Iinclude -O2
LDFLAGS = -llapack -lblas -lm
# If using OpenBLAS instead, replace the line above with:
#   LDFLAGS = -lopenblas -lm

SRCS    = src/matrix.c src/pca.c src/ica.c src/main.c
OBJS    = $(patsubst src/%.c, build/%.o, $(SRCS))
TARGET  = pca_ica_demo

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(OBJS) -o $@ $(LDFLAGS)

build/%.o: src/%.c | build
	$(CC) $(CFLAGS) -c $< -o $@

build:
	mkdir -p build

clean:
	rm -rf build $(TARGET) *.dat
