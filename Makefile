CXX=hipcc
CXX_CFLAGS=-O2 -w -std=c++14
CXX_LDFLAGS=

DIR_OBJ = gmres-cpu/obj
DIR_SRC = gmres-cpu/src
DIR_INC = gmres-cpu/inc

CPP_SRCS := $(wildcard $(DIR_SRC)/*.cpp)
# 从主程序中排除 test.cpp
MAIN_SRCS := $(filter-out $(DIR_SRC)/test.cpp, $(CPP_SRCS))

AOBJS := $(patsubst $(DIR_SRC)/%.cpp, $(DIR_OBJ)/%.o, $(MAIN_SRCS))
DEPS := $(wildcard $(DIR_INC)/*.hpp)

LIBS = -lhipsparse
INCLUDES = -I./$(DIR_INC)

PROG = gmres
TEST = test

# 默认目标：只生成主程序
all: $(PROG)

$(DIR_OBJ)/%.o: $(DIR_SRC)/%.cpp
	@mkdir -p $(DIR_OBJ)
	$(CXX) -c $(CXX_CFLAGS) $(INCLUDES) $< -o $@

$(PROG): $(AOBJS)
	$(CXX) $(CXX_CFLAGS) $(INCLUDES) $^ -o $@ $(LIBS)

# 单独生成 test，可执行 make test
$(TEST): $(DIR_SRC)/test.cpp $(DEPS)
	$(CXX) $(CXX_CFLAGS) $(INCLUDES) $< -o $@ $(LIBS)

.PHONY: clean
clean:
	rm -f $(DIR_OBJ)/*.o $(PROG) $(TEST)
