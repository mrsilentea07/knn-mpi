# all-kNN with MPI.  On Aristotle, first:  source /mnt/apps/share/pds-data/sw/env.sh
#   make            builds ./knn
#   make test       small checks on this machine (needs mpirun)
CC      = mpicc
CFLAGS ?= -O3 -Wall -Wextra
CPPFLAGS += -I../starter
HDF5   ?= -lhdf5       # on a laptop where matio brings its own: make HDF5=
LDLIBS  = -lmatio $(HDF5) -lopenblas -lm

SRC = main.c parts.c kernel.c ../starter/knnio.c

knn: $(SRC) knn.h ../starter/knnio.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $(SRC) $(LDLIBS)

# every part, on 1..5 processes (odd and even p), against a direct search
test: knn
	@for p in 1 2 3 4 5; do for part in 1 2 3; do \
	  OPENBLAS_NUM_THREADS=1 mpirun --oversubscribe -np $$p ./knn personal $$part -a 12345 -n 3001 -v 200 \
	    | grep -E 'check|total' | tr '\n' ' '; echo " [p=$$p part=$$part]"; \
	done; done

clean:
	rm -f knn
.PHONY: test clean
