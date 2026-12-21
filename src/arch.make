SPGLIB_LIB ?= /usr/local/lib/libsymspg.so
GPU_ARCH   ?= cc80,cc89

export FFLAGS  = -O2 -Mpreprocess -acc -gpu=$(GPU_ARCH) -Minfo=accel,mp -Minline -traceback -mp
export LDFLAGS = $(SPGLIB_LIB) -Wl,-rpath,$(dir $(SPGLIB_LIB))
export MPIFC   = mpif90

MKL = $(MKLROOT)/lib/intel64/libmkl_lapack95_lp64.a -Wl,--start-group \
      $(MKLROOT)/lib/intel64/libmkl_intel_lp64.a \
      $(MKLROOT)/lib/intel64/libmkl_sequential.a \
      $(MKLROOT)/lib/intel64/libmkl_core.a -Wl,--end-group -lpthread -lm
export LAPACK  = $(MKL)
export LIBS    = $(LAPACK)
