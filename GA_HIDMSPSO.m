function fmin = GA_HIDMSPSO(fhd, fId, n, d, range)
%   Implemented by Fevzi Tugrul Varna, University of Sussex.
%   F. T. Varna and P. Husbands, "Genetic Algorithm Assisted HIDMS-PSO:
%   A New Hybrid Algorithm for Global Optimisation," IEEE CEC, 2021,
%   pp. 1304-1311. https://doi.org/10.1109/CEC45853.2021.9504852

validateattributes(d, {'numeric'}, {'scalar','real','finite','integer','positive'}, mfilename, 'd');
d = double(d);
budget = 10000 * d;
if ~isscalar(n) || ~isfinite(n) || n < 16 || rem(n, 8) ~= 0
    error('GA_HIDMSPSO:PopulationSize', 'Use a swarm size divisible by eight and at least 16 for same-role peer learning.');
end
n = double(n);
if n > budget
    error('GA_HIDMSPSO:BudgetTooSmall', 'The initial swarm exceeds the evaluation budget.');
end
rand('seed', sum(100 * clock));  %#ok<RAND,CLOCK> Original uniform random generator.
showProgress = false;
communication = false;
lower = range(1);
upper = range(2);
maxSpeed = 0.15 * (upper - lower);
gaPeriod = 100;
gaGenerations = 50;
half = n / 2;
pairCount = round(0.7 * half / 2);
mutantCount = round(0.3 * half);
gaCost = half + gaGenerations * (2 * pairCount + mutantCount);
unitBudget = 9 * (budget / 10);
maxGap = 0.10 * budget / n;
minGap = 0.01 * budget / n;

nUnits = half / 4;
units = reshape(randperm(half), nUnits, 4);
rowOf = zeros(half, 1);
roleOf = zeros(half, 1);
V = zeros(n, d);
X = unifrnd(lower, upper, [n, d]);
PX = X;
F = reshape(feval(fhd, X', fId), 1, n);
used = n;
PF = F;
[fmin, GX] = updateBest(Inf, [], PF, PX);

sweep = 0;
previousStep = used / n;
while used < budget
    sweep = sweep + 1;
    active = min(n, budget - used);
    endCount = used + active;
    progress = endCount / budget;
    useUnits = endCount <= unitBudget;
    baseWeight = 0.99 + (0.2 - 0.99) / (1 + exp(-5 * (2 * progress - 1)));
    higherWeight = min(baseWeight + 0.15, 0.99);
    lowerWeight = max(baseWeight - 0.15, 0.20);
    c1 = 2.5 - 2 * progress;
    c2 = 0.5 + 2 * progress;
    step = endCount / n;
    gap = round(maxGap - (maxGap - minGap) * used / budget);
    % A GA phase can cross a reshuffle boundary between two PSO sweeps.
    reshuffle = gap > 0 && floor(step / gap) > floor(previousStep / gap);
    previousStep = step;
    if reshuffle
        % Each column is a role. Members switch units within that column.
        [~, order] = sort(rand(nUnits, 4), 1);
        units = units(order + nUnits * (0:3));
    end
    if sweep == 1 || reshuffle
        rowOf(units(:)) = repmat((1:nUnits)', 4, 1);
        roleOf(units(:)) = repelem((1:4)', nUnits);
    end

    meanCost = mean(F);  % Positions change in swarm order; costs are fixed this sweep.
    for i = 1:active
        if F(i) >= meanCost
            w = higherWeight;
        else
            w = lowerWeight;
        end
        personal = PX(i, :);
        social = GX;
        drawMasterLast = false;
        if useUnits && i <= half
            [personal, social, drawMasterLast] = unitGuides(i, rowOf(i), roleOf(i), ...
                units, X, PX, F, PF);
        end
        r1 = rand(1, d);
        r2 = rand(1, d);
        if drawMasterLast
            % Two outward strategies draw their social master after the velocity draws.
            social = PX(units(randi(nUnits), 1), :);
        end
        velocity = w * V(i, :) + c1 * r1 .* (personal - X(i, :)) ...
                               + c2 * r2 .* (social - X(i, :));
        V(i, :) = min(max(velocity, -maxSpeed), maxSpeed);
        X(i, :) = min(max(X(i, :) + V(i, :), lower), upper);

        if communication && i <= half && roleOf(i) > 1
            peer = units(randperm(nUnits, 1), roleOf(i)); %#ok<UNRCH> Optional communication.
            if PF(i) < PF(peer)
                PF(peer) = PF(i);
                PX(peer, :) = PX(i, :);
            else
                PF(i) = PF(peer);
                PX(i, :) = PX(peer, :);
            end
        end
    end

    if active == n
        F = reshape(feval(fhd, X', fId), 1, n);
    else
        F(1:active) = reshape(feval(fhd, X(1:active, :)', fId), 1, active);
    end
    used = endCount;
    betterIds = find(F(1:active) < PF(1:active));
    PF(betterIds) = F(betterIds);
    PX(betterIds, :) = X(betterIds, :);
    [fmin, GX] = updateBest(fmin, GX, PF, PX);

    % Admit only complete bursts that fit before the final PSO-only phase.
    if mod(sweep, gaPeriod) == 0 && used + gaCost <= unitBudget
        ids = [randperm(half, half/2), half + randperm(half, half/2)];
        % Survivors are sorted by cost. Mix destination IDs so neither half
        % systematically receives the better-ranked survivors.
        ids = ids(randperm(half));
        [newX, newF] = runGA(fhd, fId, X(ids, :), lower, upper, ...
            gaGenerations, pairCount, mutantCount);
        used = used + gaCost; % All seeds, both children per pair, and all mutants.
        X(ids, :) = newX;
        F(ids) = newF;
        % Returned positions guide the next PSO move with their original pbest and velocity.
        if newF(1) < fmin
            fmin = newF(1);
            GX = newX(1, :);
        end
    end
    if showProgress
        fprintf('PSO sweep %d | Evaluations %d/%d | Best cost %.8g\n', ...
            sweep, used, budget, fmin); %#ok<UNRCH> Optional progress.
    end
end
end

function [personal, social, drawMasterLast] = unitGuides(i, row, role, units, X, PX, F, PF)
personal = PX(i, :);
social = [];
drawMasterLast = false;
inward = randi([0 1]) == 0;
if role > 1
    if inward
        social = PX(units(row, 1), :);
    else
        peers = units(:, role);
        peers(row) = [];
        order = randperm(numel(peers));
        social = X(peers(order(1)), :);
    end
    return
end

slaves = units(row, 2:4);
nUnits = size(units, 1);
behaviour = randi(3);
if inward
    switch behaviour
        case 1
            % For scalar costs, MSE is the squared difference in pbest costs.
            costs = PF([i slaves]);
            if isinteger(costs)
                costs = double(costs);
            end
            [~, slot] = max(abs(costs(1) - costs(2:4)).^2);
            social = PX(slaves(slot), :);
        case 2
            [~, slot] = min(F(slaves));
            social = PX(slaves(slot), :);
        case 3
            social = mean([X(slaves(1), :); PX(slaves(2), :); X(slaves(3), :)], 1);
    end
elseif behaviour == 1
    members = units(randi(nUnits), :);
    social = mean([PX(members(1), :); X(members(2), :); ...
                   PX(members(3), :); X(members(4), :)], 1);
else
    if behaviour == 3
        % The master contributing to this average and the social master are independent.
        otherMaster = units(randi(nUnits), 1);
        personal = mean(X([slaves otherMaster], :), 1);
    end
    drawMasterLast = true;
end
end

function [best, position] = updateBest(best, position, costs, positions)
[cost, id] = min(costs);
if cost < best
    best = cost;
    position = positions(id, :);
end
end

function [population, fitness] = runGA(fhd, fId, population, lower, upper, ...
        generations, pairCount, mutantCount)
[count, d] = size(population);
total = count + 2 * pairCount + mutantCount;
candidates = zeros(total, d, 'like', population);
firstCost = feval(fhd, population(1, :)', fId);
cost = zeros(total, 1, 'like', firstCost);
cost(1) = firstCost;
for k = 2:count
    cost(k) = feval(fhd, population(k, :)', fId);
end
[fitness, order] = sort(cost(1:count), 'ascend');
population = population(order, :);
mutationCount = ceil(0.1 * d);
sigma = 0.1 * (upper - lower);

for generation = 1:generations
    candidates(1:count, :) = population;
    cost(1:count) = fitness;
    for k = 1:pairCount
        a = population(tournament(fitness), :);
        b = population(tournament(fitness), :);
        alpha = unifrnd(-0.4, 1.4, [1, d]);
        first = count + k;
        second = first + pairCount;
        % Evaluate each pair together. Keep the original column-major offspring
        % order for stable ties: parents, first children, second children, mutants.
        candidates(first, :) = min(max(alpha .* a + (1 - alpha) .* b, lower), upper);
        candidates(second, :) = min(max(alpha .* b + (1 - alpha) .* a, lower), upper);
        cost(first) = feval(fhd, candidates(first, :)', fId);
        cost(second) = feval(fhd, candidates(second, :)', fId);
    end
    for k = 1:mutantCount
        mutant = population(randi(count), :);
        coords = randsample(d, mutationCount)';
        mutant(coords) = mutant(coords) + sigma * randn(size(coords));
        index = count + 2 * pairCount + k;
        candidates(index, :) = min(max(mutant, lower), upper);
        cost(index) = feval(fhd, candidates(index, :)', fId);
    end
    [~, order] = sort(cost, 'ascend');
    survivors = order(1:count);
    population = candidates(survivors, :);
    fitness = cost(survivors);
end
fitness = fitness.';
end

function id = tournament(fitness)
contestants = randsample(numel(fitness), 3);
[~, winner] = min(fitness(contestants));
id = contestants(winner);
end