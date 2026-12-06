# frozen_string_literal: true

module NativeCoverage
  # Input validation and repository discovery do not require a native build.
  class Context
    attr_reader :head, :dirty, :repository, :run, :attempt, :pr, :open_report

    def initialize(commands, environment)
      @head = commands.capture('git', 'rev-parse', 'HEAD')
      @dirty = !commands.capture('git', 'status', '--porcelain').empty?
      @run, @attempt, @pr = %w[RUN ATTEMPT PR].map { |key| number(environment, key) }
      @open_report = environment['OPEN'] == '1'
      validate_options!(environment)
      @repository = environment['REPO'] || infer_repository(commands)
      raise Error, 'REPO must be owner/name' unless @repository.match?(%r{\A\w[\w.-]*/\w[\w.-]*\z})
    end

    private

    def number(environment, key)
      value = environment[key]
      return unless value
      raise Error, "#{key} must be a positive integer" unless value.match?(/\A[1-9]\d*\z/)

      value.to_i
    end

    def validate_options!(environment)
      raise Error, 'ATTEMPT requires RUN' if @attempt && !@run
      raise Error, 'Select RUN or PR, not both' if @run && @pr
      return if [nil, '0', '1'].include?(environment['OPEN'])

      raise Error, 'OPEN must be 0 or 1'
    end

    def infer_repository(commands)
      branch = commands.optional('git', 'symbolic-ref', '--short', 'HEAD')
      remote = commands.optional('git', 'config', '--get', "branch.#{branch}.remote") if branch
      url = commands.capture('git', 'remote', 'get-url', remote || 'origin')
      match = url.match(%r{\A(?:git@github\.com(?:-[\w.-]+)?:|https://github\.com/)([\w.-]+/[\w.-]+?)(?:\.git)?\z})
      raise Error, 'Cannot infer GitHub repository; set REPO=owner/name' unless match

      match[1]
    end
  end
end
