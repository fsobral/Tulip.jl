using LinearAlgebra
import LinearAlgebra: ldiv!

"""
    ldiv!(A::GoodBroyden, b, x)

Solve the linear system 

    B_k Δc = b, where

```math
Δc = \\begin{bmatrix}
    Δ x\\\\
    Δ x_{l}\\\\
    Δ x_{u}\\\\
    Δ y\\\\
    Δ z_{l} \\\\
    Δ z_{u}
\\end{bmatrix},
b = \\begin{bmatrix}
    ξ_p\\\\
    ξ_l\\\\
    ξ_u\\\\
    ξ_d\\\\
    ξ_{xz}^{l}\\\\
    ξ_{xz}^{u}
\\end{bmatrix}
```

The matrix B_k is constructed using auxiliary vectors stored in the GoodBroyden structure A.

This function overwrites qnc.ξp, qnc.ξl, qnc.ξu, qnc.ξd, qnc.ξxzl, qnc.ξxzu with a decomposition of b in these smaller vectors, following the above formulation. After this decomposition, the function overwrites both b and qnc.Δc with the solution of the system. 

If qnc.ξp, qnc.ξl, qnc.ξu, qnc.ξd, qnc.ξxzl already contain the desired right-hand-side, the decomposition of b can be skipped with skip = true.
"""
LinearAlgebra.ldiv!(A::GoodBroyden, b, dont_deconcatenate = true) = begin # WARNING: Essa função começa a
    # consumir mais memória com o passar das iterações. Esse aumento é bem lento,
    # e mesmo em um problema grande (QAP12) o uso de memória foi bem razoável
    # para 100 iterações, então creio que não vai ser um problema.

    qnc = A.qnc
    m   = qnc.pt.m
    n   = qnc.pt.n
    dat = qnc.dat

# Preciso construir um vetor com as flags das entradas de b que devem permanecer nulas
    mask = vcat(
        trues(n),
        dat.lflag,
        dat.uflag,
        trues(m),
        dat.lflag,
        dat.uflag
    )



#    cp_x, cp_xl, cp_xu, cp_y, cp_zl, cp_zu, cp_mu = qnc.pt_cp.x, qnc.pt_cp.xl,
#    qnc.pt_cp.xu, qnc.pt_cp.y, qnc.pt_cp.zl, qnc.pt_cp.zu, qnc.pt_cp.μ # Nomes

    if !(dont_deconcatenate) # Se os resíduos já guardam o lado direito correto, esse passo não é necessário
        # Decompõe o lado direito em vetores que a solve_newton_system! entende como lado direito
        qnc.ξp   .= b[1:m] 
        qnc.ξl   .= b[m+1:m+n] 
        qnc.ξu   .= b[m+n+1:m+2*n]
        qnc.ξd   .= b[m+2*n+1:m+3*n]
        qnc.ξxzl .= b[m+3*n+1:m+4*n] * dat.lflag
        qnc.ξxzu .= b[m+4*n+1:m+5*n] * dat.uflag
    end

    # Resolve o caso base

#    pt = A.qnc.pt
#    m  = pt.m
#    n  = pt.n

    # O comando abaixo pressupõe que o lado direito correto já está armazenado em
    # qnc. Também pressupõe que o ponto atual armazenado em qnc seja o ponto
    # antes do passo preditor (pois caso contrário, B_0 não seria a jacobiana
    # utilizada no passo preditor).
    solve_newton_system!(qnc.Δc, qnc, qnc.ξp, qnc.ξl, qnc.ξu, qnc.ξd, qnc.ξxzl,
                         qnc.ξxzu)

    mm   = A.size
    if mm > 0 

        Δc = qnc.Δc

#        b = vcat(Δc.x, Δc.xl, Δc.xu, Δc.y, Δc.zl, Δc.zu) # Constrói o lado direito

#        # inicialização de b
#        if !(isdefined(A, :b))
#            A.b = spzeros(5n+m)
#        end
#        b2 = A.b
        concatenate(qnc, b, Δc.x, Δc.xl, Δc.xu, Δc.y, Δc.zl, Δc.zu) # Constrói o lado direito

        mm   = A.size
        u    = nothing
        sb   = nothing
        rho  = nothing
        prod = nothing
        for i = 1:mm
            u    = A.u[i] # Sem intenção de fazer cópias
            sb   = A.sb[i] # Sem intenção de fazer cópias
            rho  = dot(sb, b)
            rho /= A.rho[i]

            @. b += rho * u * mask

        end

        deconcatenate(A.qnc, b, Δc.x, Δc.xl, Δc.xu, Δc.y, Δc.zl, Δc.zu)
    end

    nothing

end

"""
Update!

Calcula o escalar rho referente a iteração atual. Com isso, GB_struct guarda sb, u e rho referentes a iteração atual, bem como as mesmas informações vindas de iterações anteriores. A função termina contabilizando em GB_struct.size o número de iterações cujas informações foram guardadas até o momento. Isso atualiza GB_struct para a próxima iteração do método de Broyden.
"""
function update!(B::GoodBroyden)

    size = B.size + 1

    s = B.sb[size]

    B.rho[size] = dot(s, s .- B.u[size])

    # Substituição para evitar erros numéricos envolvendo divisão por zero

#    tol = 1.0e-8
#    if abs(B.rho[size]) <= tol
#        B.rho[size] = sign(B.rho[size])*tol
#    end

    B.size = size

end

function positivity_test(qnc, eps)

    pt = qnc.pt
    dat = qnc.dat
    pt_b = qnc.current_broyden_pt
    Δc = qnc.Δc
    n  = qnc.pt.n
    tol = 0 
# Testa se alguma entrada dos vetores pt_b.xl, pt_b.xu, pt_b.zl ou pt_b.zu são suficientemente negativas (para lidar com possíveis erros numéricos)
# As flags são para evitar analisar entradas que não tem limitantes inferiores ou superiores, pois essas são tratadas como 0 o tempo inteiro no MPC do Tulip, e por isso estou mantendo o mesmo comportamento.
if any(x -> x <= tol, pt_b.xl[dat.lflag])
        return false
    elseif any(x -> x <= tol, pt_b.xu[dat.uflag])
        return false
    elseif any(x -> x <= tol, pt_b.zl[dat.lflag])
        return false
    elseif any(x -> x <= tol, pt_b.zu[dat.uflag])
        return false
    end

    return true

end

function decrease_mu_test(qnc, sig, eps, b_alt, params, mult)

    Δ    = qnc.Δ
    Δc    = qnc.Δc
    cp_mu = qnc.pt.μ
    pt    = qnc.pt
    pt_b  = qnc.current_broyden_pt
    mu_tmp = (dot(pt.xl + mult * params.StepDampFactor * qnc.αp * Δ.xl, pt.zl + mult * params.StepDampFactor * qnc.αd * Δ.zl) + dot(pt.xu + mult * params.StepDampFactor * qnc.αp * Δ.xu, pt.zu + mult * params.StepDampFactor * qnc.αd * Δ.zu) + pt.hflag * (pt.τ * pt.κ)) / (pt.p + pt.hflag)
#    if pt_b.μ <= sig*pt.μ + 0.01*(1 - sig)*pt.μ
    if pt_b.μ <= mu_tmp   + 1.0e-8*(pt.μ - mu_tmp)
        if !(b_alt)
            return positivity_test(qnc, eps)
        end
        return true
    end
    return false

end

function primal_dual_feasibility_test(qnc, eps, rxzl_norm, rxzu_norm, epsF)
    # A checagem de viabilidade é delicada. Em alguns testes exigir isso pareceu muito rígido, e estava rejeitando muitos pontos. Em outros, não exigir leva a aceitar alguns pontos que decrescem mu, mas se tornam cada vez mais inviáveis. Outra coisa é que o ponto inicial do Tulip começa inviável, e creio que demora algumas iterações até ele ficar aceitável por esse critério.
    res = qnc.res
    dat = qnc.dat
    if max(res.rp_nrm / (one(Float64) + norm(dat.b, Inf)),
           res.rl_nrm / (one(Float64) + norm(dat.l .* dat.lflag, Inf)), 
           res.ru_nrm / (one(Float64) + norm(dat.u .* dat.uflag, Inf)), 
           res.rd_nrm / (one(Float64) + norm(dat.c, Inf)) 
#           rxzl_norm, 
#           rxzu_norm
#          ) > eps
          ) > epsF
#          ) > 1.0e-6
#          ) > 1.0e-4
#          ) > 1.0e-2
        return false 
#        return true 
    end

    return true

end

#function Broyden_parada(GB_struct, it, it_max, eps, sig, mult, params, rxzl_norm, rxzu_norm, b_alt)
#
#    qnc   = GB_struct.qnc
#    dat   = qnc.dat
#    pt    = qnc.pt
#    pt_b  = qnc.current_broyden_pt
#    Δ     = qnc.Δ
#    Δc    = qnc.Δc
#
#    accept_point  = false
#    stop          = false
#    primal_dual_feasible = primal_dual_feasibility_test(qnc, eps, rxzl_norm, rxzu_norm)
#    is_positive   = positivity_test(qnc, eps)
#    decrease_mu  = decrease_mu_test(qnc, sig, eps, b_alt, params, mult)
#
#    if primal_dual_feasible &&
#        is_positive &&
#        decrease_mu
#        stop = true
#        accept_point = true
#    end
#
#    if it >= it_max
#        stop = true
#    end
#
#    return stop, primal_dual_feasible, is_positive, decrease_mu, accept_point
#
#end 

function deconcatenate(qnc, v, x, xl, xu, y, zl, zu)

    m   = qnc.pt.m
    n   = qnc.pt.n
    x  .= v[1:n]
    xl .= v[n+1:2*n]
    xu .= v[2*n+1:3*n] 
    y  .= v[3*n+1:3*n+m] 
    zl .= v[3*n+m+1:4*n+m] 
    zu .= v[4*n+m+1:5*n+m] 

end

function concatenate(qnc, v, x, xl, xu, y, zl, zu)

    m                 = qnc.pt.m
    n                 = qnc.pt.n
    v[1:n]           .= x
    v[n+1:2*n]       .= xl
    v[2*n+1:3*n]     .= xu
    v[3*n+1:3*n+m]   .= y
    v[3*n+m+1:4*n+m] .= zl
    v[4*n+m+1:5*n+m] .= zu 

end

#"""
#Calcula a soma de todos os passos (afim escala e correções de Broyden)
#registrados até o momento em Δ e GB_struct.sb.
#
#O passo afim escala é somado considerando o tamanho de passo máximo, controlado
#pelo multiplicador 'mult'.
#
#Os passos de Broyden são dados de forma completa quando o algoritmo principal é
#utilizado. No caso do método alternativo, os vetores GB_struct.sb[i] já estão
#multiplicados de seus respectivos tamanhos de passo.
#
#Por fim, o passo que resulta desta grande soma é finalmente guardado em Δc,
#sobreescrevendo qualquer informação salva nesta estrutura.
#"""
#function calculate_resulting_step!(GB_struct, mult, params)
#
#    qnc = GB_struct.qnc
#    Δ   = qnc.Δ
#    Δc  = qnc.Δc
#    m   = qnc.pt.m
#    n   = qnc.pt.n
#
#    # Calcula a direção resultante do passo de Newton junto com os passos de
#    # Broyden
#
#    # Guarda o passo de Newton em Δc. Isto sobreescreve qualquer valor
#    # previamente salvo neste "point".
#
#    @. Δc.x  = (mult * params.StepDampFactor * qnc.αp) * Δ.x 
#    @. Δc.xl = (mult * params.StepDampFactor * qnc.αp) * Δ.xl
#    @. Δc.xu = (mult * params.StepDampFactor * qnc.αp) * Δ.xu
#    @. Δc.y  = (mult * params.StepDampFactor * qnc.αd) * Δ.y 
#    @. Δc.zl = (mult * params.StepDampFactor * qnc.αd) * Δ.zl
#    @. Δc.zu = (mult * params.StepDampFactor * qnc.αd) * Δ.zu
#
#    # Soma todas as direções de Broyden calculadas até o momento. OBS: A direção
#    # atual só estará inclusa aqui se a função update! já tiver sido executada.
##    for i=1:GB_struct.size 
##        @. Δc.x  += GB_struct.sb[i][1       : n]
##        @. Δc.xl += GB_struct.sb[i][n+1     : 2*n]
##        @. Δc.xu += GB_struct.sb[i][2*n+1   : 3*n]
##        @. Δc.y  += GB_struct.sb[i][3*n+1   : 3*n+m]
##        @. Δc.zl += GB_struct.sb[i][3*n+m+1 : 4*n+m]
##        @. Δc.zu += GB_struct.sb[i][4*n+m+1 : 5*n+m]
##    end
#
#    # Neste momento, Δc é a direção resultante do passo de Newton junto com os
#    # passos de Broyden, exceto possivelmente o último sb calculado, pois para o
#    # incluir, é necessário que a função update! tenha sido rodada após o seu
#    # cálculo. 
#
#end

#"""
#Corrige a direção de Broyden de acordo com o tamanho máximo de passo segundo
#max_step_length_pd. A direção corrigida é armazenada tanto em Δc quanto em sua
#forma concatenada sb para a utilização posterior.
#"""
#function Broyden_alternative_step!(GB_struct, mult, params) 
#    # Apelidos 
#    qnc   = GB_struct.qnc
#    pt    = qnc.pt
##    pt_cp = qnc.pt_cp
#    pt_b  = qnc.current_broyden_pt
#    Δc    = qnc.Δc
#    sb    = GB_struct.sb[GB_struct.size + 1]
#
#    # Calcula a soma de todos os passos desde o afim escala e guarda em Δc.
#
##    calculate_resulting_step!(GB_struct, mult, params)
#
##    # Recupera o iterando atual para o método alternativo
##
##    @. pt_b.x  = pt.x  + Δc.x
##    @. pt_b.xl = pt.xl + Δc.xl
##    @. pt_b.xu = pt.xu + Δc.xu
##    @. pt_b.y  = pt.y  + Δc.y
##    @. pt_b.zl = pt.zl + Δc.zl
##    @. pt_b.zu = pt.zu + Δc.zu
#
#    # Recupera a direção nova (isso é necessário, pois Δc foi sobreescrito após a
#    # função calculate_resulting_step! ser executada)
#
#    deconcatenate(qnc, sb, Δc.x, Δc.xl, Δc.xu, Δc.y, Δc.zl, Δc.zu)
#
#    # Calcula o tamanho de passo na direção nova
#
#    alpha_b_p, alpha_b_d = max_step_length_pd(pt_b, qnc.Δc) 
#
#    # Atualiza a direção nova com o tamanho de passo calculado
#
#    @. Δc.x    = (params.StepDampFactor * alpha_b_p) * Δc.x 
#    @. Δc.xl   = (params.StepDampFactor * alpha_b_p) * Δc.xl
#    @. Δc.xu   = (params.StepDampFactor * alpha_b_p) * Δc.xu
#    @. Δc.y    = (params.StepDampFactor * alpha_b_d) * Δc.y 
#    @. Δc.zl   = (params.StepDampFactor * alpha_b_d) * Δc.zl
#    @. Δc.zu   = (params.StepDampFactor * alpha_b_d) * Δc.zu
#
#    # Guarda a nova direção em sb
#
#    concatenate(qnc, sb, Δc.x, Δc.xl, Δc.xu, Δc.y, Δc.zl, Δc.zu)
#
##    # Retorna o iterando para seu valor original
##
##    @. pt.x  = pt_cp.x 
##    @. pt.xl = pt_cp.xl
##    @. pt.xu = pt_cp.xu
##    @. pt.y  = pt_cp.y 
##    @. pt.zl = pt_cp.zl
##    @. pt.zu = pt_cp.zu
#
#end

function compute_broyden_feasibility_residuals!(qnc::QNC{T}) where{T}

    #pt = qnc.pt
    pt_b = qnc.current_broyden_pt
    res  = qnc.res 
    dat  = qnc.dat

    # Primal residual
    # rp = b - A*x
    res.rp .= dat.b
    mul!(res.rp, dat.A, pt_b.x, -one(T), one(T))

    # Lower-bound residual
    # rl_j = l_j - (x_j - xl_j)  if l_j ∈ R
    #      = 0                   if l_j = -∞
    @. res.rl = ((dat.l + pt_b.xl) - pt_b.x) * dat.lflag

    # Upper-bound residual
    # ru_j = u_j - (x_j + xu_j)  if u_j ∈ R
    #      = 0                   if u_j = +∞
    @. res.ru = (dat.u - (pt_b.x + pt_b.xu)) * dat.uflag

    # Dual residual
    # rd = c - (A'y + zl - zu)
    res.rd .= dat.c
    mul!(res.rd, transpose(dat.A), pt_b.y, -one(T), one(T))
    @. res.rd += pt_b.zu .* dat.uflag - pt_b.zl .* dat.lflag

#    # Residuals norm
    res.rp_nrm = norm(res.rp, Inf)
    res.rl_nrm = norm(res.rl, Inf)
    res.ru_nrm = norm(res.ru, Inf)
    res.rd_nrm = norm(res.rd, Inf)
#
#    # Compute primal and dual bounds
#    qnc.primal_objective = dot(dat.c, pt.x) + dat.c0
#    qnc.dual_objective   = (
#                            dot(dat.b, pt.y)
#                            + dot(dat.l .* dat.lflag, pt.zl)
#                            - dot(dat.u .* dat.uflag, pt.zu)
#                           ) + dat.c0

    return nothing
end

"""
compute_corrector!

Esta função calcula a direção de Broyden. Apenas na primeira iteração, ela deve
utilizar a função solve_newton_system!, a qual intencionalmente usará sem qualquer
atualização qnc.kkt, que guarda a fatorização da matriz dos coeficientes utilizada
para o cálculo do passo preditor. Em outras palavras, estamos usando a jacobiana
calculada no passo preditor como a matriz inicial no método de Broyden.

Os resíduos precisam corresponder aos resíduos do ponto mais atual do método de 
Broyden, e também o ponto mais atual do método de Broyden deve estar guardado
em qnc.current_broyden_pt.

"""
function compute_corrector!(GB_struct, mult, sig, it_max, eps, params, b_alt = false)
    qnc = GB_struct.qnc
    dat = qnc.dat
#    pt = qnc.current_broyden_pt # NOTICE: in this function, pt doesn't follow our convention of pt = qnc.pt. Instead, we use pt = qnc.current_broyden_pt.
    Δ = qnc.Δ
    Δc = qnc.Δc

#    # Step length for affine-scaling direction
#    αp_aff, αd_aff = qnc.αp, qnc.αd
#    μₐ = (
#        dot((@. ((pt.xl + αp_aff * Δ.xl) * dat.lflag)), pt.zl .+ αd_aff .* Δ.zl)
#        + dot((@. ((pt.xu + αp_aff * Δ.xu) * dat.uflag)), pt.zu .+ αd_aff .* Δ.zu)
#    ) / pt.p
    


    # Compute Broyden corrector
    @timeit qnc.timer "Broyden" accept_point = Broyden!(GB_struct, mult, sig, it_max, eps, params, b_alt) # aqui faremos diferente #solve_newton_system!(qnc.Δc, qnc,
        #qnc.ξp, qnc.ξl, qnc.ξu, qnc.ξd, qnc.ξxzl, qnc.ξxzu
    #)

    # TODO: check Newton system residuals, perform iterative refinement if needed
    return accept_point
end

#"""
#Calcula a primeira direção de Broyden e guarda em Δc. Esta função sobreescreve
#Δc, GB_struct.qnc.res e os ξ's.
#"""
#function calculate_first_broyden_step!(GB_struct, mult, params, sig)
#
#    # Apelidos 
#    qnc   = GB_struct.qnc
#    dat = qnc.dat
#    pt    = qnc.pt
##    pt_cp = qnc.pt_cp
#    pt_b  = qnc.current_broyden_pt
#    Δc    = qnc.Δc
##    cp_mu = qnc.pt_cp.μ
#
#    # Calcula a direção completa de Broyden e guarda em Δc.
#    ldiv!(GB_struct, GB_struct.b, true) # Pressupõe que os resíduos após o passo de Newton estejam guardados em qnc
#
#end

#"""
#Calcula o novo vetor u, armazenando-o em GB_struct. AVISO: Durante o processo,
#Δc será sobreescrito. 
#"""
#function calculate_broyden_u!(GB_struct, mult, params, sig)
#
#    # Apelidos 
#    qnc   = GB_struct.qnc
#    dat     = qnc.dat
#    pt    = qnc.pt
##    pt_cp = qnc.pt_cp
#    pt_b  = qnc.current_broyden_pt
#    Δc    = qnc.Δc
#    m     = qnc.pt.m
#    n     = qnc.pt.n
#    sb    = GB_struct.sb[GB_struct.size + 1]
##    cp_mu = qnc.pt_cp.μ
#
#
#
##    calculate_resulting_step!(GB_struct, mult, params)
#
##    # Atualizar o ponto e calcula os resíduos
##
##    @. pt_b.x  = pt.x  +  Δc.x  + sb[1       : n]
##    @. pt_b.xl = pt.xl +  Δc.xl + sb[n+1     : 2*n]
##    @. pt_b.xu = pt.xu +  Δc.xu + sb[2*n+1   : 3*n]
##    @. pt_b.y  = pt.y  +  Δc.y  + sb[3*n+1   : 3*n+m]
##    @. pt_b.zl = pt.zl +  Δc.zl + sb[3*n+m+1 : 4*n+m]
##    @. pt_b.zu = pt.zu +  Δc.zu + sb[4*n+m+1 : 5*n+m]
##
##    compute_broyden_feasibility_residuals!(qnc)
##    @. qnc.ξxzl = (sig * pt.μ .- pt.xl .* pt.zl) .* dat.lflag
##    @. qnc.ξxzu = (sig * pt.μ .- pt.xu .* pt.zu) .* dat.uflag
#
#    #    # Calcular novo u
##
##    calculate_broyden_residuals!(GB_struct, sig) 
#
##
##    # Retorna o iterando para seu valor original
##
##    @. pt.x  = pt_cp.x 
##    @. pt.xl = pt_cp.xl
##    @. pt.xu = pt_cp.xu
##    @. pt.y  = pt_cp.y 
##    @. pt.zl = pt_cp.zl
##    @. pt.zu = pt_cp.zu
#
#    # inicialização de u
#    if  !(isassigned(GB_struct.u, GB_struct.size + 1))
#        # Cria o vetor u
#        GB_struct.u[GB_struct.size + 1] = spzeros(5*n+m)
#    end
#
#    u = GB_struct.u[GB_struct.size + 1]
#
#    ldiv!(GB_struct, GB_struct.b, true) # Pressupõe que os resíduos do iterando mais atual estejam
#    # guardados em qnc
#    concatenate(qnc, u, Δc.x, Δc.xl, Δc.xu, Δc.y, Δc.zl, Δc.zu)
#
#end
#
#"""
#Esta função realiza o cálculo da direção de Broyden atual (passo cheio), e a
#armazena tanto em Δc quanto em sb para uso posterior. No caso do método
#alternativo, são guardados os passos já ajustados de acordo com o tamanho de
#passo dado por max_step_length_pd. 
#"""
#function calculate_broyden_sb!(it, GB_struct, mult, params, sig, b_alt)
#
#    # Apelidos
#    qnc     = GB_struct.qnc
#    m       = qnc.pt.m
#    n       = qnc.pt.n
#    dat     = qnc.dat
##    pt_cp   = qnc.pt_cp
#    Δ       = qnc.Δ
#    Δc      = qnc.Δc
#    gb_size = GB_struct.size
#    sb      = GB_struct.sb[gb_size + 1]
##    cp_mu   = qnc.pt_cp.μ
#
## Preciso construir um vetor com as flags das entradas de sb que devem permanecer nulas
#    mask = vcat(
#        trues(n),
#        dat.lflag,
#        dat.uflag,
#        trues(m),
#        dat.lflag,
#        dat.uflag
#    )
#
#    if it == 1 # Na primeira iteração é diferente
#        # Calcula a primeira direção de Broyden e guarda em Δc.
#        calculate_first_broyden_step!(GB_struct, mult, params, sig)
#
#
#        concatenate(qnc, sb, Δc.x, Δc.xl, Δc.xu, Δc.y, Δc.zl, Δc.zu) # preenche o
#        # sb com as entradas de Δc 
#
#    else
#
#        @. sb  = ((dot(GB_struct.sb[gb_size], GB_struct.u[gb_size]) / GB_struct.rho[gb_size]) * GB_struct.u[gb_size]) * mask
#        @. sb += GB_struct.u[gb_size] * mask
#
#        sb *= 0
#
#        deconcatenate(GB_struct.qnc, sb, Δc.x, Δc.xl, Δc.xu, Δc.y, Δc.zl, Δc.zu)
#    end
#
#    # Após o if-else acima, sb armazena a direção de Broyden da iteração atual
#
#    # Apenas para o método alternativo: controla o tamanho do passo de Broyden. Isso é feito multiplicando cada entrada de sb por um parâmetro máximo tal que a não negatividade seja garantida.
#    if b_alt 
#        Broyden_alternative_step!(GB_struct, mult, params)
#    end
#
#end

function compute_Broyden_starting_point(qnc, params, mult, sig)

    # Apelidos
    dat     = qnc.dat
    pt      = qnc.pt
    pt_b    = qnc.current_broyden_pt
    Δ       = qnc.Δ
    Δc      = qnc.Δc
    m       = qnc.pt.m
    n       = qnc.pt.n

    # Construção do iterando inicial do método de Broyden. 
    #### Guarda o iterando atual do Tulip (sem dar o passo preditor)
    copyto!(pt_b.x , pt.x)
    copyto!(pt_b.xl, pt.xl)
    copyto!(pt_b.xu, pt.xu)
    copyto!(pt_b.y , pt.y)
    copyto!(pt_b.zl, pt.zl)
    copyto!(pt_b.zu, pt.zu)
    pt_b.τ = pt.τ
    pt_b.κ = pt.κ
    #### Aplica o passo preditor, construindo assim o ponto inicial para o método de Broyden
    @. pt_b.x  += (mult * params.StepDampFactor * qnc.αp) * Δ.x 
    @. pt_b.xl += (mult * params.StepDampFactor * qnc.αp) * Δ.xl
    @. pt_b.xu += (mult * params.StepDampFactor * qnc.αp) * Δ.xu
    @. pt_b.y  += (mult * params.StepDampFactor * qnc.αd) * Δ.y 
    @. pt_b.zl += (mult * params.StepDampFactor * qnc.αd) * Δ.zl
    @. pt_b.zu += (mult * params.StepDampFactor * qnc.αd) * Δ.zu
    #### Calcula mu do pt_b e guarda nele
    update_mu!(pt_b)
    #### Atualizar os resíduos
    compute_broyden_feasibility_residuals!(qnc)
    @. qnc.ξxzl = (sig * pt.μ .- pt_b.xl .* pt_b.zl) .* dat.lflag
    @. qnc.ξxzu = (sig * pt.μ .- pt_b.xu .* pt_b.zu) .* dat.uflag

end

function update_Broyden_iterate!(GB_struct, sig)

    # Apelidos
    qnc     = GB_struct.qnc
    dat     = qnc.dat
    pt      = qnc.pt
    pt_b    = qnc.current_broyden_pt
    Δ       = qnc.Δ
    Δc      = qnc.Δc
    m       = qnc.pt.m
    n       = qnc.pt.n

    #### Aplica o passo de Broyden
    @. pt_b.x  += Δc.x 
    @. pt_b.xl += Δc.xl
    @. pt_b.xu += Δc.xu
    @. pt_b.y  += Δc.y 
    @. pt_b.zl += Δc.zl
    @. pt_b.zu += Δc.zu
    #### Calcula mu do pt_b e guarda nele
    update_mu!(pt_b)
    #### Atualizar os resíduos
    compute_broyden_feasibility_residuals!(qnc)
    @. qnc.ξxzl = (sig * pt.μ .- pt_b.xl .* pt_b.zl) .* dat.lflag
    @. qnc.ξxzu = (sig * pt.μ .- pt_b.xu .* pt_b.zu) .* dat.uflag

    # Norma dos resíduos relacionados a complementaridade (usaremos apenas se quisermos exigir a convergência do método de Broyden)
    rxzl_nrm = norm(qnc.ξxzl, Inf)
    rxzu_nrm = norm(qnc.ξxzu, Inf)

    return rxzl_nrm, rxzl_nrm

end

"""
perform_Broyden_update!

Esta função atualiza os dados necessários em GB_struct para conseguirmos inverter B_{k+1}, onde k é a iteração de Broyden atual. Mais especificamente, preenche GB_struct com o vetor u que falta para podermos calcular a inversa da matriz dos coeficientes na próxima iteração.

"""
function perform_Broyden_update!(GB_struct)

    # Apelidos 
    qnc   = GB_struct.qnc
    dat   = qnc.dat
    pt    = qnc.pt
    pt_b  = qnc.current_broyden_pt
    Δc    = qnc.Δc
    m     = qnc.pt.m
    n     = qnc.pt.n
    sb    = GB_struct.sb[GB_struct.size + 1]

    # inicialização de u
    if  !(isassigned(GB_struct.u, GB_struct.size + 1))
        # Cria o vetor u
        GB_struct.u[GB_struct.size + 1] = spzeros(5*n+m)
    end

    u = GB_struct.u[GB_struct.size + 1]

    # Resolve o sistema, mas guarda a solução em Δc
    ldiv!(GB_struct, GB_struct.b) # Pressupõe que os resíduos do iterando mais atual estejam guardados em qnc
    # Concatena a solução de Δc em u
    concatenate(qnc, u, Δc.x, Δc.xl, Δc.xu, Δc.y, Δc.zl, Δc.zu)

    # Atualiza a estrutura GB_struct 
    update!(GB_struct)

end

"""
solve_Broyden_system!

Esta função resolve o sistema de Broyden, onde a matriz dos coeficientes pode ser determinada pelas informações em GB_struct, e o lado direito por informaçõesem qnc. Esta função modifica Δc e GB_struct.sb[GB_struct.size + 1], onde este último é uma concatenação das direções em Δc.

"""
function solve_Broyden_system!(GB_struct :: GoodBroyden, qnc :: QNC, it, b_alt, params)

    gb_size = GB_struct.size
    m       = qnc.pt.m
    n       = qnc.pt.n
    dat     = qnc.dat
    Δc      = qnc.Δc
    pt_b    = qnc.current_broyden_pt

    # Inicialização de sb (direção de Broyden)
    if  !(isassigned(GB_struct.sb, GB_struct.size + 1))
        # Cria o vetor sb dentro de GB_struct e guarda a direção nele
        GB_struct.sb[GB_struct.size + 1] = spzeros(5*n+m) 
    end
    sb = GB_struct.sb[GB_struct.size + 1]

    # Calcula o vetor sb
    
    #### Preciso construir um vetor com as flags das entradas de sb que devem permanecer nulas
    mask = vcat(
        trues(n),
        dat.lflag,
        dat.uflag,
        trues(m),
        dat.lflag,
        dat.uflag
    )

    if it == 1 # Na primeira iteração é diferente
        # Calcula a primeira direção de Broyden e guarda em Δc.
        ldiv!(GB_struct, GB_struct.b) # Pressupõe que os resíduos após o passo de Newton estejam guardados em qnc

        # Controlar o tamanho de passo no método alternativo
        if b_alt
            # Calcula o tamanho máximo de passo de modo a manter a positividade
            alpha_b_p, alpha_b_d = max_step_length_pd(pt_b, qnc.Δc)
            # Atualiza a direção nova com o tamanho de passo calculado
            @. Δc.x    = (params.StepDampFactor * alpha_b_p) * Δc.x 
            @. Δc.xl   = (params.StepDampFactor * alpha_b_p) * Δc.xl
            @. Δc.xu   = (params.StepDampFactor * alpha_b_p) * Δc.xu
            @. Δc.y    = (params.StepDampFactor * alpha_b_d) * Δc.y 
            @. Δc.zl   = (params.StepDampFactor * alpha_b_d) * Δc.zl
            @. Δc.zu   = (params.StepDampFactor * alpha_b_d) * Δc.zu
        end

        # Concatena as partes de Δc em um único vetor sb
        concatenate(qnc, sb, Δc.x, Δc.xl, Δc.xu, Δc.y, Δc.zl, Δc.zu) # preenche o sb com as entradas de Δc 

    else
        # Calcula sb pelas fórmulas do Broyden Bom eficiente
        @. sb  = ((dot(GB_struct.sb[gb_size], GB_struct.u[gb_size]) / GB_struct.rho[gb_size]) * GB_struct.u[gb_size]) * mask
        @. sb += GB_struct.u[gb_size] * mask

        # Desconcatena sb para guardar as direções no formato do Tulip
        deconcatenate(GB_struct.qnc, sb, Δc.x, Δc.xl, Δc.xu, Δc.y, Δc.zl, Δc.zu)

        # Controlar o tamanho de passo no método alternativo
        if b_alt
            # Calcula o tamanho máximo de passo de modo a manter a positividade
            alpha_b_p, alpha_b_d = max_step_length_pd(pt_b, qnc.Δc)
            # Atualiza a direção nova com o tamanho de passo calculado
            @. Δc.x    = (params.StepDampFactor * alpha_b_p) * Δc.x 
            @. Δc.xl   = (params.StepDampFactor * alpha_b_p) * Δc.xl
            @. Δc.xu   = (params.StepDampFactor * alpha_b_p) * Δc.xu
            @. Δc.y    = (params.StepDampFactor * alpha_b_d) * Δc.y 
            @. Δc.zl   = (params.StepDampFactor * alpha_b_d) * Δc.zl
            @. Δc.zu   = (params.StepDampFactor * alpha_b_d) * Δc.zu
            # Concatena as partes de Δc em um único vetor sb
            concatenate(qnc, sb, Δc.x, Δc.xl, Δc.xu, Δc.y, Δc.zl, Δc.zu) # preenche o sb com as entradas de Δc 
        end

    end
    # Ao final desse if-else, ambos Δc e sb guardam os mesmos vetores, apenas com uma organização própria (sb guarda no formato que vemos no Broyden Bom eficiente, e Δc, no formato aceito pelo Tulip). Se for utilizado o método alternativo, então esses vetores guardam as mesmas direções, mas já multiplicadas pelo tamanho de passo que preserva a positividade.

end

function broyden_stopping_criteria(GB_struct, eps, sig, mult, params, rxzl_norm, rxzu_norm, b_alt, epsF)

    qnc   = GB_struct.qnc
    dat   = qnc.dat
    pt    = qnc.pt
    pt_b  = qnc.current_broyden_pt
    Δ     = qnc.Δ
    Δc    = qnc.Δc

    primal_dual_feasible = primal_dual_feasibility_test(qnc, eps, rxzl_norm, rxzu_norm, epsF)
    is_positive   = positivity_test(qnc, eps)
    decrease_mu  = decrease_mu_test(qnc, sig, eps, b_alt, params, mult)

    if primal_dual_feasible &&
        is_positive &&
        decrease_mu
        return true
    end

    return false

end 

function Broyden!(GB_struct, mult, sig, it_max, eps, params, b_alt = false)

    # Apelidos
    qnc     = GB_struct.qnc
    dat     = qnc.dat
    pt      = qnc.pt
    pt_b    = qnc.current_broyden_pt
    Δ       = qnc.Δ
    Δc      = qnc.Δc
    m       = qnc.pt.m
    n       = qnc.pt.n
    res     = qnc.res

    # Inicialização do vetor Δc
    @. Δc.x  = 0 
    @. Δc.xl = 0 
    @. Δc.xu = 0 
    @. Δc.y  = 0 
    @. Δc.zl = 0 
    @. Δc.zu = 0

    # inicialização de b, da estrutura GoodBroyden
    if !(isdefined(GB_struct.b, :b))
        GB_struct.b = spzeros(5n+m)
    end

    # Construção do iterando inicial do método de Broyden. 
    compute_Broyden_starting_point(qnc, params, mult, sig)

    epsF = max(res.rp_nrm, res.rl_nrm, res.ru_nrm, res.rd_nrm) 

    # Laço principal
    accept_point = false
    for it=1:it_max
        solve_Broyden_system!(GB_struct, qnc, it, b_alt, params) # Descobre a direção
        rxzl_nrm, rxzu_nrm = update_Broyden_iterate!(GB_struct, sig) # Atualiza o iterando
        perform_Broyden_update!(GB_struct) # Atualiza a matriz
        # Se o critério de parada tiver sido satisfeito, pare e aceite o ponto.
        if broyden_stopping_criteria(GB_struct, eps, sig, mult, params, rxzl_nrm, rxzu_nrm, b_alt, epsF)
            accept_point = true
            break
        end
        qnc.nitb += 1 # contabiliza as iterações de Broyden
        if b_alt
            qnc.n_corr_alt += 1 # contabiliza apenas as iterações do método alternativo
        end
    end

    # Reconstrói a direção de Broyden
    
    @. Δc.x  = pt_b.x  - pt.x 
    @. Δc.xl = pt_b.xl - pt.xl
    @. Δc.xu = pt_b.xu - pt.xu
    @. Δc.y  = pt_b.y  - pt.y 
    @. Δc.zl = pt_b.zl - pt.zl
    @. Δc.zu = pt_b.zu - pt.zu

    # Como a direção Δc foi construída pela diferença, erros de cancelamento podem acontecer, e gerar pontos negativos, mesmo depois da verificação de não negatividade. Para evitar isso, vamos corrigir a direção acima pelo seu tamanho máximo de passo, o qual já deve ser bem próximo de 1.
    if !(b_alt)
        alp_cor_p, alp_cor_d = max_step_length_pd(pt, qnc.Δc)
        @. Δc.x    = (params.StepDampFactor * alp_cor_p) * Δc.x 
        @. Δc.xl   = (params.StepDampFactor * alp_cor_p) * Δc.xl
        @. Δc.xu   = (params.StepDampFactor * alp_cor_p) * Δc.xu
        @. Δc.y    = (params.StepDampFactor * alp_cor_d) * Δc.y 
        @. Δc.zl   = (params.StepDampFactor * alp_cor_d) * Δc.zl
        @. Δc.zu   = (params.StepDampFactor * alp_cor_d) * Δc.zu
    end

    return accept_point
end

#function Broyden2!(GB_struct, mult, sig, it_max, eps, params, b_alt = false) # Quero descontinuar essa versão da função e trocar ela por uma versão mais limpa
#
#    # Apelidos
#    qnc     = GB_struct.qnc
#    dat     = qnc.dat
#    pt      = qnc.pt
#    pt_b    = qnc.current_broyden_pt
#    Δ     = qnc.Δ
#    Δc    = qnc.Δc
#    #pt_cp  = qnc.pt_cp
#    m       = qnc.pt.m
#    n       = qnc.pt.n
#    #cp_mu  = qnc.pt_cp.μ
#
#    # Inicialização do vetor Δc
#    @. Δc.x  = 0 
#    @. Δc.xl = 0 
#    @. Δc.xu = 0 
#    @. Δc.y  = 0 
#    @. Δc.zl = 0 
#    @. Δc.zu = 0
#
#    # inicialização de b, da estrutura GoodBroyden
#    if !(isdefined(GB_struct.b, :b))
#        GB_struct.b = spzeros(5n+m)
#    end
#
#    # Construção do iterando inicial do método de Broyden. Este estamos permitidos de modificar como quisermos.
#    #### Guarda o iterando atual do Tulip (sem dar o passo preditor)
#    copyto!(pt_b.x , pt.x)
#    copyto!(pt_b.xl, pt.xl)
#    copyto!(pt_b.xu, pt.xu)
#    copyto!(pt_b.y , pt.y)
#    copyto!(pt_b.zl, pt.zl)
#    copyto!(pt_b.zu, pt.zu)
#    pt_b.τ = pt.τ
#    pt_b.κ = pt.κ
#
#    #### Atualiza pt_b com o passo preditor
#    ######## Guarda em Δc a direção preditora multiplicada pelo seu tamanho de passo (mult incluido!)
#    calculate_resulting_step!(GB_struct, mult, params)
#    ######## Aplica afim escala (ja com mult aplicado) ao pt_b
##    @. pt_b.x  = pt.x  + Δc.x
##    @. pt_b.xl = pt.xl + Δc.xl
##    @. pt_b.xu = pt.xu + Δc.xu
##    @. pt_b.y  = pt.y  + Δc.y
##    @. pt_b.zl = pt.zl + Δc.zl
##    @. pt_b.zu = pt.zu + Δc.zu
#    # Calcula mu do pt_b e guarda nele
#    update_mu!(pt_b)
#
#    # Atualizar os resíduos
#    compute_broyden_feasibility_residuals!(qnc)
#    @. qnc.ξxzl = (sig * pt.μ .- pt_b.xl .* pt_b.zl) .* dat.lflag
#    @. qnc.ξxzu = (sig * pt.μ .- pt_b.xu .* pt_b.zu) .* dat.uflag
#
#    # Laço principal
#
#    rxzl_norm = 0
#    rxzu_norm = 0
#    for it=1:it_max
#
#        # 1 ETAPA: Calcula sb
#
#        gb_size = GB_struct.size
#
#        # inicialização de sb
#        if  !(isassigned(GB_struct.sb, GB_struct.size + 1))
#            # Cria o vetor sb dentro de GB_struct e guarda a direção nele
#            GB_struct.sb[GB_struct.size + 1] = spzeros(5*n+m) 
#        end
#
#        sb = GB_struct.sb[GB_struct.size + 1]
#
#        calculate_broyden_sb!(it, GB_struct, mult, params, sig, b_alt)
#
#        # 4 ETAPA: Prepara a próxima iteração
#        GB_struct.size += 1
#        calculate_resulting_step!(GB_struct, mult, params) # Calcula a soma de todos os passos desde o afim escala e guarda em Δc.
#        GB_struct.size -= 1
#        #### Atualiza o iterando do método de Broyden apenas para calcular os resíduos
#        @. pt_b.x  = pt.x  + Δc.x
#        @. pt_b.xl = pt.xl + Δc.xl
#        @. pt_b.xu = pt.xu + Δc.xu
#        @. pt_b.y  = pt.y  + Δc.y
#        @. pt_b.zl = pt.zl + Δc.zl
#        @. pt_b.zu = pt.zu + Δc.zu
#        update_mu!(pt_b)
#
#        #### Atualiza os resíduos
#        compute_broyden_feasibility_residuals!(qnc)
#        @. qnc.ξxzl = (sig * pt.μ .- pt_b.xl .* pt_b.zl) .* dat.lflag
#        @. qnc.ξxzu = (sig * pt.μ .- pt_b.xu .* pt_b.zu) .* dat.uflag
#
#        rxzl_norm = norm(qnc.ξxzl, Inf)
#        rxzu_norm = norm(qnc.ξxzu, Inf)
#
#        # 2 ETAPA: Calcula u
#
#        # Calcula o vetor u e guarda na estrutura GB_struct
#        calculate_broyden_u!(GB_struct, mult, params, sig) # TODO: Revisar o cálculo de u, pois acho que está calculando u errado após as minhas modificações recentes. Ou o u está sendo calculado errado, ou o sb, mas acho que o u é o mais provável.
#
#        # 3 ETAPA: Atualiza a estrutura Good Broyden
#        # (calcula rho e aumenta GB_struct.size)
#
#        update!(GB_struct)
#
#        # 5 ETAPA: Critério de parada
#
#        # Stopping criteria
#
#        stop, primal_dual_feasible, is_positive, decrease_mu, accept_point = Broyden_parada(GB_struct, it, it_max,
#                                                         eps, sig, mult, params, rxzl_norm, rxzu_norm, b_alt)
#
#        if stop == true
#            params.OutputLevel > 0 &&
#            println("Parou por que? stop / primal_dual_feasible / is_positive / decrease_mu / accept_point : ",
#                    (stop, primal_dual_feasible, is_positive, decrease_mu, accept_point))
#            qnc.nitb += it # contabiliza as iterações de Broyden
#            if b_alt
#                qnc.n_corr_alt += it
#            end
#
#            # Reconstrói Δc, pois esse vetor foi perdido no calculo de u.
#            calculate_resulting_step!(GB_struct, mult, params) # Calcula a soma de todos os passos desde o afim escala e guarda em Δc.
#
#            return accept_point
#        end
#
#    end
#
#end

function reset_GoodBroyden!(GB::GoodBroyden)
    # Não é necessário resetar qnc, pois essa entrada sempre vai ser ocupada pela mesma estrutura que já havia sido criada. Portanto, resetamos apenas os outros campos.
#    for i=1:GB.size
#        u    = GB.u[i]
#        sb   = GB.sb[i]
#        u   .= 0
#        sb  .= 0
#    end
#    GB.rho .= 0
    GB.size = 0
end

function Quasi_Newton_Corrector!(qnc::QNC, params, GB_struct, sig_max = 0.9995, eps=1.0e-8)

    # Names

    dat     = qnc.dat
    pt      = qnc.pt
    pt_b    = qnc.current_broyden_pt
    res     = qnc.res
    Δ       = qnc.Δ
    Δc      = qnc.Δc
    m, n, p = pt.m, pt.n, pt.p
    A       = dat.A
    b       = dat.b
    c       = dat.c
    it_max  = qnc.it_max_broyden

    qncGB     = GB_struct.qnc # TODO: É o mesmo que usar qnc no lugar de qncGB, mas precisaria substituir tudo.

    mult    = 1.0
    mult_min = 0.5 # Menor valor aceitável para mult. Lembre que mult perto de 0 significa dar passos preditores quase nulos.
    alpha_m = 0.5*(GB_struct.qnc.αp + GB_struct.qnc.αd)


    t_max = 3 # Número máximo de tentativas de Broyden
    standard_broyden_success = false
    for t=1:t_max # Laço do Broyden padrão (passo de tamanho fixo 1)

        # Calcula o mult (redução no passo de preditor)
        if t_max == 1
            mult = 1.0
        else
            mult  = 1.0 + ((mult_min - 1.0)/(t_max - 1.0))*(t - 1.0) #min((t - t_max)/(1 - t_max), 1.0e-4)
        end
        # Calcula o sigma
        sig     = min(sig_max, 1.0 - mult*alpha_m) 

        qnc.n_tent_broyden += 1
        params.OutputLevel > 0 && println("Testagem: ", t)
        params.OutputLevel > 0 && println("Alfa (médio) = ", alpha_m)
        params.OutputLevel > 0 && println("mult * Alfa (médio) = ", mult*alpha_m)
        params.OutputLevel > 0 && println("Sigma = ", sig)

        b_status = compute_corrector!(GB_struct, mult, sig, it_max, eps, params)

        reset_GoodBroyden!(GB_struct) # Resetar a estrutura GoodBroyden para a próxima iteração

        params.OutputLevel > 0 && println("Status (Broyden) = ", b_status)

        nothing

        if b_status # Aceitou o ponto
            qnc.n_sucesso_b_padrao += 1 # Contabilizar o sucesso do Broyden padrão
            standard_broyden_success = true
            break # Interrompe o laço for
        end
    end

#    if standard_broyden_success # O Broyden padrão conseguiu definir o próximo iterando
#        return nothing # Interrompe a função aqui 
#    end

    alternative_broyden_success = false # Define o status do método alternativo
    if !(standard_broyden_success) # O Broyden padrão não encontrou o próximo iterando
        println("WARNING: Não foi possível determinar alpha e sigma de modo a \
                obter a convergência do passo corretor. Isso pode ter ocorrido \
                pois o ponto inicial não estava próximo o suficiente do caminho \
                central. Para contornar isso, será aplicado um método \
                quasi-newton alternativo.")

        t_max = 1 # A princípio, queremos fazer só uma iteração desse método, mas deixei isso aqui para podermos testar
        alternative_broyden_success = false
        for t=1:t_max # Laço do Broyden alternativo (passos controlados para manter a não-negatividade)

            # Calcula o mult (redução no passo de preditor)
            if t_max == 1
                mult = 1.0
            else
                mult  = 1.0 + ((mult_min - 1.0)/(t_max - 1.0))*(t - 1.0) #min((t - t_max)/(1 - t_max), 1.0e-4)
            end
            # Calcula o sigma
            sig     = min(sig_max, 1.0 - mult*alpha_m) 

            b_status = compute_corrector!(GB_struct, mult, sig, it_max, eps, params, true)
            reset_GoodBroyden!(GB_struct) # Resetar a estrutura GoodBroyden para a próxima iteração

            if b_status # Aceitou o ponto
                qnc.n_sucesso_b_alt += 1 # Contabiliza o sucesso do método alternativo
                alternative_broyden_success = true
                break # Interrompe o laço for
            end
        end
    end

    if !(standard_broyden_success) && !(alternative_broyden_success)  # Ambos os métodos de Broyden padrão e alternativo não conseguiram encontrar o próximo iterando

        println("WARNING: O método alternativo falhou. Andando apenas na \
                direção preditora, sem correções...")
        qnc.n_it_b_fails += 1 # Contabiliza as iterações onde só foram feitos passos preditores
        qnc.n_sucesso_somente_preditor += 1 # Conta o número de vezes em que o passo preditor foi aceito para definir o próximo iterando

        # Simplesmente andar na direção preditora, sem correções
        
        @. Δc.x  = (params.StepDampFactor * qncGB.αp) * Δ.x
        @. Δc.xl = (params.StepDampFactor * qncGB.αp) * Δ.xl
        @. Δc.xu = (params.StepDampFactor * qncGB.αp) * Δ.xu
        @. Δc.y  = (params.StepDampFactor * qncGB.αd) * Δ.y
        @. Δc.zl = (params.StepDampFactor * qncGB.αd) * Δ.zl
        @. Δc.zu = (params.StepDampFactor * qncGB.αd) * Δ.zu

    end

    # Resetar a estrutura GB_struct
    reset_GoodBroyden!(GB_struct)

end

#function Quasi_Newton_Corrector2!(qnc::QNC, params, GB_struct, sig_max = 0.9995, eps=1.0e-8)
#
#    # Names
#
#    dat     = qnc.dat
#    pt      = qnc.pt
#    pt_b    = qnc.current_broyden_pt
#    res     = qnc.res
#    Δ       = qnc.Δ
#    Δc      = qnc.Δc
#    m, n, p = pt.m, pt.n, pt.p
#    A       = dat.A
#    b       = dat.b
#    c       = dat.c
#    it_max  = qnc.it_max_broyden
#
#    ######### É bom levar em conta que o Tulip resolve um sistema envolvendo as
#    ######### seguintes condições KKT:
#    ######### A^T \lambda + zl - zu  = c
#    #########                   A x  = b
#    #########           xl_i * zl_i  = \tau, i = 1, ..., n
#    #########           xu_i * zu_i  = \tau, i = 1, ..., n
#    #########        xl, xu, zl, zu >= 0
#    ######### Então, eles estão em busca de um ponto com 5 entradas (que também
#    ######### são vetores): (x, xl, xu, zl, zu).
#    ######### Também vou deixar aqui mais duas fórmulas para eu lembrar depois:
#    ######### x - xl = l
#    ######### x + xu = u
#
#    #GB_struct = GoodBroyden(qnc, it_max)
#    qncGB     = GB_struct.qnc # TODO: É o mesmo que usar qnc no lugar de qncGB, mas precisaria substituir tudo.
#
#    mult    = 1.0
#    alpha_m = 0.5*(GB_struct.qnc.αp + GB_struct.qnc.αd)
##    sig     = min(sig_max, 1.0 - alpha_m) # OBS: contas recentes (2025) mostram que
#    # escolher sigma igual à 1 - alpha é mais interessante. Como na prática 
#    # estamos usando dois alphas, estou considerando a média dos dois.
#
#    t = 1
#    t_max = 3
#    while true
#
#        # Calcula o mult (redução no passo de preditor)
#        if t_max == 1
#            mult = 1.0
#        else
#            mult  = 1.0 + ((1.0e-4 - 1.0)/(t_max - 1.0))*(t - 1.0) #min((t - t_max)/(1 - t_max), 1.0e-4)
#        end
#        # Calcula o sigma
#        sig     = min(sig_max, 1.0 - mult*alpha_m) # OBS: contas recentes (2025) mostram que
#
#        qnc.n_tent_broyden += 1
#        params.OutputLevel > 0 && println("Testagem: ", t)
#        params.OutputLevel > 0 && println("Alfa (médio) = ", alpha_m)
#        params.OutputLevel > 0 && println("mult * Alfa (médio) = ", mult*alpha_m)
#        params.OutputLevel > 0 && println("Sigma = ", sig)
#
#        b_status       = compute_corrector!(GB_struct, mult, sig, it_max, eps, params) 
##        GB_struct.size = 0 # Resetar a estrutura GoodBroyden para a próxima iteração
#        reset_GoodBroyden!(GB_struct) # Resetar a estrutura GoodBroyden para a próxima iteração
#
#        params.OutputLevel > 0 && println("Status (Broyden) = ", b_status)
#        if b_status == true # Se encontrar um ponto em F_0 com decréscimo de mu, pare.
##            calculate_resulting_step!(GB_struct, mult, params)
#            qnc.n_sucesso_b_padrao += 1
#            break
#        end
#        #mult *= eps^(1/t_max)#0.5
#        #sig   = min(sig_max, 1.0 - mult*alpha_m) # OBS: contas recentes (2025)
#        # mostram que escolher sigma igual à 1 - alpha é mais interessante
#
##        # Descarta os deslocamentos feitos durante o método de Broyden e retorna mu
##        # para seu valor original 
##
##        @. qncGB.pt.x  = cp_x
##        @. qncGB.pt.xl = cp_xl
##        @. qncGB.pt.xu = cp_xu
##        @. qncGB.pt.y  = cp_y
##        @. qncGB.pt.zl = cp_zl
##        @. qncGB.pt.zu = cp_zu
##        qncGB.pt.μ     = cp_mu
#
#        ##### AQUI COMEÇA O MÉTODO ALTERNATIVO #####
#
#        if t == t_max # 3 por padrao # 30 iterações é suficiente para praticamente
#            # zerar a diferença entre sig_max e sig (ela fica na ordem de 4.66e-10)
#
#            #error("Erro induzido no método alternativo para fins de debug.")
#            println("WARNING: Não foi possível determinar alpha e sigma de modo a \
#                    obter a convergência do passo corretor. Isso pode ter ocorrido \
#                    pois o ponto inicial não estava próximo o suficiente do caminho \
#                    central. Para contornar isso, será aplicado um método \
#                    quasi-newton alternativo.")
#
#            sig = min(sig_max, 1.0 - 0.5*(GB_struct.qnc.αp + GB_struct.qnc.αd)) # OBS:
#            # contas recentes (2025) mostram que escolher sigma igual à 1 - alpha é
#            # mais interessante. Como na prática estamos usando dois alphas, estou
#            # considerando a média dos dois.
#            mult = 1.0
#            b_status = compute_corrector!(GB_struct, mult, sig, it_max, eps, params, true)
##            calculate_resulting_step!(GB_struct, mult, params)
#
#            if !(b_status)
#
#                println("WARNING: O método alternativo falhou. Andando apenas na \
#                        direção preditora, sem correções...")
#                qnc.n_it_b_fails += 1
#                qnc.n_sucesso_somente_preditor += 1
#
##                # Descarta os deslocamentos feitos durante o método de Broyden e
##                # retorna mu para seu valor original
##
##                @. qncGB.pt.x  = cp_x
##                @. qncGB.pt.xl = cp_xl
##                @. qncGB.pt.xu = cp_xu
##                @. qncGB.pt.y  = cp_y
##                @. qncGB.pt.zl = cp_zl
##                @. qncGB.pt.zu = cp_zu
##                qncGB.pt.μ     = cp_mu
#
#                # Anda apenas na direção preditora
#
#                @. Δc.x  = (params.StepDampFactor * qncGB.αp) * Δ.x
#                @. Δc.xl = (params.StepDampFactor * qncGB.αp) * Δ.xl
#                @. Δc.xu = (params.StepDampFactor * qncGB.αp) * Δ.xu
#                @. Δc.y  = (params.StepDampFactor * qncGB.αd) * Δ.y
#                @. Δc.zl = (params.StepDampFactor * qncGB.αd) * Δ.zl
#                @. Δc.zu = (params.StepDampFactor * qncGB.αd) * Δ.zu
#
#            else
#                qnc.n_sucesso_b_alt += 1
#            end
#
#            break
#
#        end
#
#        t += 1
#    end
#
##    # Retorna o ponto para sua posição inicial.
##
##    pt.x  .= cp_x
##    pt.xl .= cp_xl
##    pt.xu .= cp_xu
##    pt.y  .= cp_y
##    pt.zl .= cp_zl
##    pt.zu .= cp_zu
#
#    # Reseta o GB_struct
#
#    reset_GoodBroyden!(GB_struct)
#
#end
