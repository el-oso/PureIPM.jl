struct BoxQP{T <: AbstractFloat}
    n::Int
    Q::Matrix{T}
    c::Vector{T}
    l::Vector{T}
    u::Vector{T}
end
