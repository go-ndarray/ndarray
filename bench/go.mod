module github.com/go-ndarray/ndarray/bench

go 1.27.5

require (
	github.com/go-ndarray/ndarray v0.47.0
	github.com/go-scikit/refbench v0.4.1
)

require (
	github.com/aclements/go-moremath v0.0.0-20210112150236-f10218a38794 // indirect
	github.com/go-blas/blas v0.2.1 // indirect
	github.com/go-fft/fft v0.29.0 // indirect
	github.com/go-fleettools/fleettools v0.226.0 // indirect
	github.com/go-simd/floats v0.42.0 // indirect
	github.com/inconshreveable/mousetrap v1.1.0 // indirect
	github.com/spf13/cobra v1.10.2 // indirect
	github.com/spf13/pflag v1.1.0 // indirect
	golang.org/x/mod v0.43.0 // indirect
	golang.org/x/perf v0.0.0-20261209194708-331cfee220ce // indirect
	golang.org/x/sys v0.51.0 // indirect
	golang.org/x/tools v0.53.0 // indirect
)

replace github.com/go-ndarray/ndarray => ../

tool (
	github.com/go-fleettools/fleettools/cmd/covblocks
	golang.org/x/perf/cmd/benchstat
)
