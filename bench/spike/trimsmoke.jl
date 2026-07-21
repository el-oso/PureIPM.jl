module TrimSmoke
using PureBLAS
Base.@ccallable function smoke(n::Cint)::Cint
    nn = Int(n)
    A = Matrix{Float32}(undef, nn, nn)
    @inbounds for j in 1:nn, i in 1:nn
        A[i, j] = i == j ? 2.0f0 : 0.0f0
    end
    x = ones(Float32, nn)
    try
        PureBLAS.potrf!(A; uplo = 'L')
    catch
        return Cint(1)
    end
    PureBLAS.trsv!(A, x; uplo = 'L', trans = 'N')
    return Cint(x[1] > 0 ? 0 : 2)
end
end
